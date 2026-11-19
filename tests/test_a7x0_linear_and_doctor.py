import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], dtype: str = "torch.float16") -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = "xpu:0"
        self.dim_count = len(shape)
        self.add_called_with = None

    def dim(self) -> int:
        return self.dim_count

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> "_FakeTensor":
        return self

    def reshape(self, *new_shape: int) -> "_FakeTensor":
        if len(new_shape) == 1 and isinstance(new_shape[0], tuple):
            new_shape = new_shape[0]
        resolved = []
        total = 1
        for s in self.shape:
            total *= s
        neg_idx = None
        known = 1
        for idx, val in enumerate(new_shape):
            if val == -1:
                neg_idx = idx
                resolved.append(1)
            else:
                known *= val
                resolved.append(val)
        if neg_idx is not None:
            resolved[neg_idx] = total // known
        return _FakeTensor(tuple(resolved), dtype=self.dtype)

    def t(self) -> "_FakeTensor":
        return _FakeTensor((self.shape[1], self.shape[0]), dtype=self.dtype)

    def view(self, dtype: str) -> "_FakeTensor":
        if dtype == "torch.uint8" and self.dtype == "torch.int32":
            return _FakeTensor((self.shape[0], self.shape[1] * 4), dtype=dtype)
        return _FakeTensor(self.shape, dtype=dtype)

    def to(self, dtype: str) -> "_FakeTensor":
        return _FakeTensor(self.shape, dtype=dtype)

    def numel(self) -> int:
        total = 1
        for s in self.shape:
            total *= s
        return total

    def add_(self, other):
        self.add_called_with = other
        return self


class TestA7X0LinearDispatchAndDoctor(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = dict(os.environ)
        self.state = install_mock_torch_and_vllm()
        import torch

        torch.uint8 = "torch.uint8"
        torch.int32 = "torch.int32"
        torch.empty = lambda shape, dtype="torch.float16", device="xpu:0": _FakeTensor(
            tuple(shape), dtype=dtype
        )

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_fp16_unquantized_dispatch_decode_vs_prefill(self) -> None:
        import torch
        import torch.nn.functional as F
        from vllm_intel_a7x0.linear_dispatch import a7x0_unquantized_gemm

        calls: list[str] = []
        torch.ops._a7x0_C = SimpleNamespace(
            esimd_gemv_fp16=lambda x, w, b, out: (calls.append("esimd_fp16"), out)[1]
        )
        orig_linear = F.linear
        try:
            F.linear = lambda x, w, b=None: (
                calls.append("fallback_linear"),
                _FakeTensor((x.shape[0], w.shape[0])),
            )[1]

            layer = SimpleNamespace()
            w = _FakeTensor((256, 512), dtype="torch.float16")
            x_decode = _FakeTensor((2, 512), dtype="torch.float16")
            out_d = a7x0_unquantized_gemm(layer, x_decode, w, None)
            self.assertEqual(out_d.shape, (2, 256))
            self.assertEqual(calls[-1], "esimd_fp16")

            x_prefill = _FakeTensor((16, 512), dtype="torch.float16")
            out_p = a7x0_unquantized_gemm(layer, x_prefill, w, None)
            self.assertEqual(out_p.shape, (16, 256))
            self.assertEqual(calls[-1], "fallback_linear")
        finally:
            F.linear = orig_linear

    def test_wna16_dispatch_decode_vs_prefill(self) -> None:
        import torch
        from vllm_intel_a7x0.linear_dispatch import a7x0_wna16_apply

        calls: list[str] = []
        torch.ops._a7x0_C = SimpleNamespace(
            esimd_gemv_w4a16=lambda x, w, s, zp, out, gs: (
                calls.append("esimd_w4a16"),
                out,
            )[1]
        )
        torch.ops._xpu_C = SimpleNamespace(
            int4_gemm_w4a16=lambda x, wt, bias, s, zp, gs, gidx: (
                calls.append("onednn_w4a16"),
                _FakeTensor((x.shape[0], s.shape[1])),
            )[1]
        )

        # N=256, K=512 -> w_q [256, 64] int32, w_s [4, 256] fp16
        w_q = _FakeTensor((256, 64), dtype="torch.int32")
        w_s = _FakeTensor((4, 256), dtype="torch.float16")
        w_zp = _FakeTensor((1,), dtype="torch.int8")
        kernel = SimpleNamespace(
            config=SimpleNamespace(group_size=128, zero_points=False),
            _get_weight_params=lambda lyr: (w_q, w_s, w_zp),
        )
        layer = SimpleNamespace()

        x_dec = _FakeTensor((1, 512), dtype="torch.float16")
        out_d = a7x0_wna16_apply(kernel, layer, x_dec)
        self.assertEqual(out_d.shape, (1, 256))
        self.assertEqual(calls[-1], "esimd_w4a16")
        self.assertTrue(hasattr(layer, "_a7x0_esimd_w4a16_cache"))

        x_pre = _FakeTensor((32, 512), dtype="torch.float16")
        out_p = a7x0_wna16_apply(kernel, layer, x_pre)
        self.assertEqual(out_p.shape, (32, 256))
        self.assertEqual(calls[-1], "onednn_w4a16")

    def test_fp64_gumbel_disabled_on_a7x0(self) -> None:
        import torch
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        cfg = SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, use_fp64_gumbel=True),
            additional_config=None,
            parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        )
        ArcA7X0Platform.check_and_update_config(cfg)
        self.assertFalse(cfg.model_config.use_fp64_gumbel)

    def test_doctor_recommendations_for_mixed_and_single_a7x0(self) -> None:
        from vllm_intel_a7x0 import doctor

        # Single A750 (8 GiB, 28 Xe-cores)
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * 1024**3, 448)
        ]
        rep_750 = doctor.diagnose_a7x0_environment()
        self.assertEqual(rep_750["devices"][0]["xe_cores"], 28)
        self.assertIn("--max-model-len 4096", rep_750["recommended_command"])
        self.assertIn("--dtype float16", rep_750["recommended_command"])

        # Mixed A770 (16G) + A750 (8G) -> recommends Pipeline Parallelism
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3, 512),
            FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * 1024**3, 448),
        ]
        rep_mix = doctor.diagnose_a7x0_environment()
        self.assertEqual(rep_mix["recommended_parallelism"], "pp_recommended")
        self.assertIn("--pipeline-parallel-size 2", rep_mix["recommended_command"])
        text = doctor.format_doctor_report(rep_mix)
        self.assertIn("28 Xe-cores", text)
        self.assertIn("32 Xe-cores", text)
        # Ensure JSON serializable
        json.dumps(rep_mix)


if __name__ == "__main__":
    unittest.main()
