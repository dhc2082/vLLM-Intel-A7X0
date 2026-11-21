# SPDX-License-Identifier: Apache-2.0
"""Run actual decode kernels in a fresh process, isolated from the mock XPU suite."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


def check_native_decode():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return 77
        raise
    if not torch.xpu.is_available():
        return 77

    from vllm_intel_a7x0.device_detect import is_arc_a7x0_device
    devices = [i for i in range(torch.xpu.device_count()) if is_arc_a7x0_device(i)]
    if not devices:
        return 77
    import vllm_intel_a7x0._a7x0_C  # noqa: F401
    torch.manual_seed(42)

    # Interleave two non-default streams per device, then visit each device again.
    # Producing the inputs and consuming the outputs on the selected stream also
    # exercises the ordering contract of the native launches.
    streams = [torch.xpu.Stream(device=i) for _ in range(2) for i in devices]
    pending = []
    for index, stream in enumerate(streams):
        with torch.xpu.stream(stream):
            value = float(index % 3 + 1)
            dev = stream.device
            k, n = 2048, 128
            x = torch.full((1, k), value, device=dev, dtype=torch.float16)
            w = torch.ones(n, k, device=dev, dtype=torch.float16)
            packed = torch.full((n, k // 2), 0x99, device=dev, dtype=torch.uint8)
            scales = torch.ones(n, k // 128, device=dev, dtype=torch.float16)
            out = torch.full((1, n), float("nan"), device=dev, dtype=torch.float16)
            torch.ops._a7x0_C.esimd_gemv_fp16(x, w, None, out)
            fp16 = out.clone()
            out.fill_(float("nan"))
            torch.ops._a7x0_C.esimd_gemv_w4a16(x, packed, scales, None, out, 128)
            signed = torch.ones(n // 8, k // 4, 8, 4, device=dev, dtype=torch.int8)
            wscale = torch.ones(n, device=dev)
            xscale = torch.ones(1, device=dev)
            int8 = torch.ops._a7x0_C.xmx_w8a8(x.to(torch.int8), signed, xscale, wscale, None, x.dtype)
            pending.append((stream, fp16, out.clone(), int8.clone(), value * k))
    for stream, fp16, int4, int8, expected in pending:
        stream.synchronize()
        for actual in (fp16, int4, int8):
            torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from bench_a7x0_kernels import _bench_rmsnorm
    for i in devices:
        with torch.xpu.device(i):
            identity = torch.eye(32, dtype=torch.int8).reshape(4, 8, 8, 4).transpose(1, 2).contiguous().xpu()
            ties = torch.tensor([127, .5, 1.5, 2.5, -127, -.5, -1.5, -2.5] * 4, dtype=torch.float16).reshape(1, 32)
            rounded = torch.ops._a7x0_C.xmx_w8a8_dynamic(
                ties.xpu(), identity, torch.ones(32, device="xpu"), None, torch.float16
            )
            torch.testing.assert_close(rounded.cpu(), ties.round(), rtol=0, atol=0)
            for m, k in ((1, 32), (1, 544), (2, 256), (3, 2560), (4, 10240), (8, 32), (9, 2560)):
                n = 72
                x = torch.randint(-128, 128, (m, k), dtype=torch.int8)
                weight = torch.randint(-128, 128, (n, k), dtype=torch.int8)
                packed = weight.reshape(n // 8, 8, k // 4, 4).transpose(1, 2).contiguous().xpu()
                xs = torch.rand(m, 1) / 128
                ws = torch.rand(n) / 128
                ref = (x.int() @ weight.int().T).float() * xs * ws
                for dtype in (torch.float16, torch.float32):
                    bias = torch.randn(n, dtype=dtype)
                    actual = torch.ops._a7x0_C.xmx_w8a8(
                        x.xpu(), packed, xs.xpu(), ws.xpu(), bias.xpu(), dtype
                    )
                    torch.testing.assert_close(actual.cpu(), (ref + bias).to(dtype))
                    activation = torch.randn(m, k, dtype=dtype)
                    if m > 1:
                        activation[0].zero_()
                    scale = (activation.abs().amax(1, keepdim=True).float() / 127).clamp_min(
                        1e-5
                    ).to(dtype).float()
                    qx = (activation.float() / scale).round().clamp(-128, 127).int()
                    expected = (qx @ weight.int().T).float() * scale * ws + bias
                    dynamic = torch.ops._a7x0_C.xmx_w8a8_dynamic(
                        activation.xpu(), packed, ws.xpu(), bias.xpu(), dtype
                    )
                    torch.testing.assert_close(dynamic.cpu(), expected.to(dtype))
            for m, k in ((1, 1024), (4, 2560), (8, 1032), (1, 24), (9, 1032)):
                for fused in (False, True):
                    for weighted in (False, True):
                        _bench_rmsnorm(torch, f"xpu:{i}", m, k, fused, weighted, 0, 1)
    return 0


class TestNativeDecode(unittest.TestCase):
    def test_gemv_streams_and_rmsnorm_parity(self):
        env = os.environ.copy()
        env["VLLM_A7X0_PARALLEL_RMSNORM_SHAPES"] = ",".join(
            f"{kind}:{shape}" for kind in ("rms", "fused")
            for shape in ("1x1024", "4x2560", "8x1032")
        )
        result = subprocess.run([sys.executable, "-B", __file__], env=env, check=False)
        if result.returncode == 77:
            self.skipTest("requires PyTorch XPU and a visible Arc A750/A770")
        self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    sys.exit(check_native_decode())
