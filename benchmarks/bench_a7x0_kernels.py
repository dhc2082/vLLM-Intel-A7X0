#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Kernel parity & GDDR6 memory bandwidth benchmark suite for Intel Arc A7X0.

Supports two execution modes:
- `--simulate`: Runs without physical Arc GPUs or PyTorch/XPU installed; computes
  logical tensor bytes and bandwidth lower bounds for execution time on Arc A770
  (560 GB/s) and Arc A750 (512 GB/s), and emits structured JSON/text summaries.
- Live XPU mode (on an A770/A750 host with PyTorch XPU + `vllm_intel_a7x0._a7x0_C`):
  verifies numerical parity against PyTorch reference implementations and measures
  effective GB/s and microseconds per invocation for:
    1. FP16 GEMV (`_a7x0_C.esimd_gemv_fp16`)
    2. W4A16 Group-128 GEMV (`_a7x0_C.esimd_gemv_w4a16`)
    3. ESIMD RMSNorm and Fused Add-RMSNorm (`_a7x0_C.esimd_fused_add_rmsnorm`)
    4. SYCL SIMD16 Split-K Decode PagedAttention (`_a7x0_C.paged_attn_decode`)

Compare two fresh processes using the same seed and --rmsnorm-shape options.
Use --serial-rmsnorm for the baseline and --parallel-rmsnorm for the candidate.
To override the device defaults with measured shapes, set
VLLM_A7X0_PARALLEL_RMSNORM_SHAPES before starting the worker, e.g.
rms:1x2560,fused:4x3584. Only opt in shapes that win with and without weight.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
import json
import os
from statistics import median
import sys
import time
from typing import Any

SKU_PEAK_BANDWIDTH_GBPS: dict[str, float] = {
    "A770": 560.0,
    "A750": 512.0,
}


@dataclass(frozen=True)
class KernelWorkloadResult:
    kernel: str
    shape_desc: str
    bytes_transferred: int
    theoretical_min_us: float
    measured_us: float | None
    effective_gbps: float | None
    peak_bw_pct: float | None
    max_abs_err: float | None
    mode: str
    host_call_us: float | None = None
    device_elapsed_us: float | None = None


def _theoretical_us(bytes_transferred: int, peak_gbps: float) -> float:
    return (bytes_transferred / (peak_gbps * 1e9)) * 1e6


DEFAULT_RMS_SHAPES = ((1, 2560), (4, 3584), (8, 1032))
DEFAULT_FP16_SHAPES = ((1, 4096, 4096), (1, 4096, 12288))


def _rms_workloads(shapes: Sequence[tuple[int, int]]) -> Iterator[tuple]:
    for rows, width in shapes:
        for fused in (False, True):
            for weighted in (False, True):
                kernel = "esimd_fused_add_rmsnorm" if fused else "esimd_rmsnorm"
                desc = f"M={rows},K={width},weight={int(weighted)},fp16"
                logical_bytes = ((4 if fused else 2) * rows + int(weighted)) * width * 2
                yield rows, width, fused, weighted, kernel, desc, logical_bytes


def build_standard_workloads(
    sku: str = "A770", rms_shapes: Sequence[tuple[int, int]] = DEFAULT_RMS_SHAPES,
    fp16_shapes: Sequence[tuple[int, int, int]] = DEFAULT_FP16_SHAPES,
) -> list[KernelWorkloadResult]:
    """Build analytical workload specs representative of 7B-14B LLM decode."""
    peak = SKU_PEAK_BANDWIDTH_GBPS.get(sku.upper(), 512.0)

    specs: list[tuple[str, str, int]] = [
        *(("esimd_gemv_fp16", f"M={m},K={k},N={n}", 2 * (n * k + m * k + m * n))
          for m, k, n in fp16_shapes),
        # M=1, K=4096, N=4096 W4A16 (packed INT4 weights + fp16 scales + fp16 x/y)
        (
            "esimd_gemv_w4a16",
            "M=1,K=4096,N=4096,g=128",
            4096 * (4096 // 2) + 4096 * (4096 // 128) * 2 + 4096 * 2 + 4096 * 2,
        ),
        *((kernel, desc, size) for *_, kernel, desc, size in _rms_workloads(rms_shapes)),
        # M=4, 2*D=22016 (D=11008) ESIMD SwiGLU decode: read 2*D, write D
        ("esimd_silu_and_mul", "M=4,D=11008,fp16", 4 * 3 * 11008 * 2),
        # M=4, QH=32, KVH=8, D=128 RoPE in-place: read/write Q,K + cos_sin
        (
            "esimd_rotary_embedding",
            "M=4,QH=32,KVH=8,D=128,neox",
            4 * 2 * (32 + 8) * 128 * 2 + 4 * 128 * 2,
        ),
        # B=1, q_heads=32, kv_heads=8, hs=128, ctx=2048 NHD decode PagedAttention (K+V+Q+O)
        (
            "paged_attn_decode",
            "B=1,QH=32,KVH=8,D=128,CTX=2048",
            2 * 2048 * 8 * 128 * 2 + 2 * 32 * 128 * 2,
        ),
    ]

    results: list[KernelWorkloadResult] = []
    for kernel, desc, total_bytes in specs:
        results.append(
            KernelWorkloadResult(
                kernel=kernel,
                shape_desc=desc,
                bytes_transferred=total_bytes,
                theoretical_min_us=round(_theoretical_us(total_bytes, peak), 3),
                measured_us=None,
                effective_gbps=None,
                peak_bw_pct=None,
                max_abs_err=None,
                mode="simulated",
            )
        )
    return results


def _measure_xpu_kernel(
    fn: Callable[[], Any], warmup: int, iters: int, torch_mod: Any,
    prepare: Callable[[], None] | None = None,
) -> tuple[float, float, float]:
    """Median synchronized latency, host call, and XPU event interval (microseconds)."""
    stream = torch_mod.xpu.current_stream()
    for _ in range(warmup):
        if prepare is not None:
            prepare()
        fn()
    stream.synchronize()

    wall_us, host_us, device_us = [], [], []
    for _ in range(iters):
        if prepare is not None:
            prepare()
            stream.synchronize()
        start = time.perf_counter_ns()
        fn()
        submitted = time.perf_counter_ns()
        stream.synchronize()
        wall_us.append((time.perf_counter_ns() - start) / 1000)
        host_us.append((submitted - start) / 1000)

    # Collect stream timestamps separately to keep event overhead out of host timings.
    begin = torch_mod.xpu.Event(enable_timing=True)
    end = torch_mod.xpu.Event(enable_timing=True)
    for _ in range(iters):
        if prepare is not None:
            prepare()
        begin.record(stream)
        fn()
        end.record(stream)
        end.synchronize()
        device_us.append(begin.elapsed_time(end) * 1000)
    return median(wall_us), median(host_us), median(device_us)


def _bench_rmsnorm(torch, dev, rows, width, fused, weighted, warmup, iters):
    source = torch.randn((rows, width), dtype=torch.float16, device=dev) * 0.2
    weight = torch.randn_like(source[0]) if weighted else None
    output = torch.empty_like(source)
    eps = 1e-6
    squares_input = source.float()
    prepare = None
    if fused:
        initial_residual = torch.randn_like(source) * 0.2
        residual = torch.empty_like(source)
        squares_input = squares_input + initial_residual.float()

        def prepare():
            output.copy_(source)
            residual.copy_(initial_residual)

        def run():
            torch.ops._a7x0_C.esimd_fused_add_rmsnorm(output, residual, weight, eps)

        prepare()
    else:
        def run():
            torch.ops._a7x0_C.esimd_rmsnorm(source, weight, output, eps)

    run()
    rounded = squares_input.half()
    if fused:
        torch.testing.assert_close(residual, rounded, rtol=0, atol=0)
    ref = rounded.float() * torch.rsqrt(squares_input.square().mean(-1, keepdim=True) + eps)
    if weighted:
        ref *= weight.float()
    ref = ref.half()
    torch.testing.assert_close(output, ref, rtol=1e-3, atol=1e-4)
    error = (output - ref).abs().max().item()
    return error, _measure_xpu_kernel(run, warmup, iters, torch, prepare)


def run_live_xpu_benchmarks(
    device_id: int = 0,
    warmup: int = 10,
    iters: int = 50,
    rms_shapes: Sequence[tuple[int, int]] = DEFAULT_RMS_SHAPES,
    fp16_shapes: Sequence[tuple[int, int, int]] = DEFAULT_FP16_SHAPES,
) -> tuple[str, list[KernelWorkloadResult]]:
    """Run live XPU numerical parity and timing benchmarks."""
    if iters < 1:
        raise ValueError(f"--iters must be >= 1, got {iters}")
    if warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {warmup}")

    import torch
    import torch.nn.functional as F

    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        raise RuntimeError("PyTorch XPU device is not available.")

    torch.xpu.set_device(device_id)
    torch.xpu.manual_seed(42)
    dev = torch.device(f"xpu:{device_id}")
    from vllm_intel_a7x0.device_detect import classify_a7x0_device

    info = classify_a7x0_device(device_id)
    sku = info.sku.split("-")[0]
    if sku not in SKU_PEAK_BANDWIDTH_GBPS:
        pci_id = getattr(torch.xpu.get_device_properties(device_id), "device_id", None)
        sku = {0x56A0: "A770", 0x56A1: "A750"}.get(pci_id)
        if sku is None:
            raise RuntimeError(f"Expected an Arc A750 or A770, got {info.name}")
    peak = SKU_PEAK_BANDWIDTH_GBPS[sku]

    try:
        import vllm_intel_a7x0._a7x0_C  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Native extension `vllm_intel_a7x0._a7x0_C` is required for live benchmarks."
        ) from exc

    results: list[KernelWorkloadResult] = []

    # 1a. FP16 GEMV parity & bandwidth
    for m, k, n in fp16_shapes:
        x = torch.randn((m, k), dtype=torch.float16, device=dev) * 0.1
        w = torch.randn((n, k), dtype=torch.float16, device=dev).mul_(0.1)
        out = torch.empty((m, n), dtype=torch.float16, device=dev)
        ref = F.linear(x, w)
        torch.ops._a7x0_C.esimd_gemv_fp16(x, w, None, out)
        torch.xpu.synchronize()
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=1e-3)
        err_fp16 = float((out - ref).abs().max().item())
        us_fp16, host_us, device_us = _measure_xpu_kernel(
            lambda x=x, w=w, out=out: torch.ops._a7x0_C.esimd_gemv_fp16(x, w, None, out),
            warmup,
            iters,
            torch,
        )
        bytes_fp16 = 2 * (n * k + m * k + m * n)
        gbps_fp16 = bytes_fp16 / (us_fp16 * 1e3)
        results.append(
            KernelWorkloadResult(
                kernel="esimd_gemv_fp16",
                shape_desc=f"M={m},K={k},N={n}",
                bytes_transferred=bytes_fp16,
                theoretical_min_us=round(_theoretical_us(bytes_fp16, peak), 3),
                measured_us=round(us_fp16, 2),
                host_call_us=round(host_us, 2),
                device_elapsed_us=round(device_us, 2),
                effective_gbps=round(gbps_fp16, 2),
                peak_bw_pct=round(100.0 * gbps_fp16 / peak, 1),
                max_abs_err=round(err_fp16, 6),
                mode="live_xpu",
            )
        )

    # 1b. W4A16 Group-128 GEMV parity & bandwidth (M=1, K=4096, N=4096, g=128)
    wm, wk, wn, wg = 1, 4096, 4096, 128
    n_groups = wk // wg
    wx = torch.randn((wm, wk), dtype=torch.float16, device=dev) * 0.1
    # Generate symmetric uint4 nibbles centered around 8 with unit-scale FP16 scales
    q_nibbles = torch.randint(0, 16, (wn, wk), dtype=torch.int32, device=dev)
    w_q_u8 = (q_nibbles[:, 0::2] | (q_nibbles[:, 1::2] << 4)).to(torch.uint8).contiguous()
    w_scales = (torch.rand((wn, n_groups), dtype=torch.float16, device=dev) * 0.04) + 0.01
    w_deq = (
        (q_nibbles.to(torch.float16) - 8.0).reshape(wn, n_groups, wg)
        * w_scales.unsqueeze(-1)
    ).reshape(wn, wk)
    w_ref = F.linear(wx, w_deq)
    w_out = torch.empty((wm, wn), dtype=torch.float16, device=dev)
    torch.ops._a7x0_C.esimd_gemv_w4a16(wx, w_q_u8, w_scales, None, w_out, wg)
    torch.xpu.synchronize()
    torch.testing.assert_close(w_out, w_ref, rtol=2e-3, atol=1e-3)
    err_w4 = float((w_out - w_ref).abs().max().item())
    us_w4, host_us, device_us = _measure_xpu_kernel(
        lambda: torch.ops._a7x0_C.esimd_gemv_w4a16(wx, w_q_u8, w_scales, None, w_out, wg),
        warmup,
        iters,
        torch,
    )
    bytes_w4 = wn * (wk // 2) + wn * n_groups * 2 + wk * 2 + wn * 2
    gbps_w4 = bytes_w4 / (us_w4 * 1e3)
    results.append(
        KernelWorkloadResult(
            kernel="esimd_gemv_w4a16",
            shape_desc=f"M={wm},K={wk},N={wn},g={wg}",
            bytes_transferred=bytes_w4,
            theoretical_min_us=round(_theoretical_us(bytes_w4, peak), 3),
            measured_us=round(us_w4, 2),
            host_call_us=round(host_us, 2),
            device_elapsed_us=round(device_us, 2),
            effective_gbps=round(gbps_w4, 2),
            peak_bw_pct=round(100.0 * gbps_w4 / peak, 1),
            max_abs_err=round(err_w4, 6),
            mode="live_xpu",
        )
    )

    for rows, width, fused, weighted, kernel, desc, size in _rms_workloads(rms_shapes):
        err, (wall, host, device) = _bench_rmsnorm(
            torch, dev, rows, width, fused, weighted, warmup, iters
        )
        gbps = size / (wall * 1e3)
        results.append(KernelWorkloadResult(
            kernel=kernel, shape_desc=desc, bytes_transferred=size,
            theoretical_min_us=round(_theoretical_us(size, peak), 3),
            measured_us=round(wall, 2), effective_gbps=round(gbps, 2),
            peak_bw_pct=round(100.0 * gbps / peak, 1), max_abs_err=round(err, 6),
            mode="live_xpu", host_call_us=round(host, 2), device_elapsed_us=round(device, 2),
        ))

    # 3. SYCL SIMD16 Decode PagedAttention parity & bandwidth
    b, qh, kvh, hs_dim, blk_sz, ctx_len = 1, 32, 8, 128, 16, 2048
    n_blks = ctx_len // blk_sz
    q_t = torch.randn((b, qh, hs_dim), dtype=torch.float16, device=dev) * 0.2
    k_c = torch.randn((n_blks, blk_sz, kvh, hs_dim), dtype=torch.float16, device=dev) * 0.2
    v_c = torch.randn((n_blks, blk_sz, kvh, hs_dim), dtype=torch.float16, device=dev) * 0.2
    bt = torch.arange(n_blks, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([ctx_len], dtype=torch.int32, device=dev)
    attn_out = torch.empty_like(q_t)
    scale = 1.0 / (hs_dim**0.5)

    # Reference SDPA
    k_ref = k_c.reshape(ctx_len, kvh, hs_dim).transpose(0, 1).unsqueeze(0)
    v_ref = v_c.reshape(ctx_len, kvh, hs_dim).transpose(0, 1).unsqueeze(0)
    k_rep = k_ref.repeat_interleave(qh // kvh, dim=1)
    v_rep = v_ref.repeat_interleave(qh // kvh, dim=1)
    q_ref = q_t.unsqueeze(2)
    attn_ref = F.scaled_dot_product_attention(q_ref, k_rep, v_rep, scale=scale).squeeze(2)

    torch.ops._a7x0_C.paged_attn_decode(q_t, k_c, v_c, bt, sl, attn_out, scale, 0.0, -1)
    torch.xpu.synchronize()
    err_attn = float((attn_out - attn_ref).abs().max().item())
    us_attn, host_us, device_us = _measure_xpu_kernel(
        lambda: torch.ops._a7x0_C.paged_attn_decode(
            q_t, k_c, v_c, bt, sl, attn_out, scale, 0.0, -1
        ),
        warmup,
        iters,
        torch,
    )
    bytes_attn = 2 * ctx_len * kvh * hs_dim * 2 + 2 * qh * hs_dim * 2
    gbps_attn = bytes_attn / (us_attn * 1e3)
    results.append(
        KernelWorkloadResult(
            kernel="paged_attn_decode",
            shape_desc=f"B={b},QH={qh},KVH={kvh},D={hs_dim},CTX={ctx_len}",
            bytes_transferred=bytes_attn,
            theoretical_min_us=round(_theoretical_us(bytes_attn, peak), 3),
            measured_us=round(us_attn, 2),
            host_call_us=round(host_us, 2),
            device_elapsed_us=round(device_us, 2),
            effective_gbps=round(gbps_attn, 2),
            peak_bw_pct=round(100.0 * gbps_attn / peak, 1),
            max_abs_err=round(err_attn, 6),
            mode="live_xpu",
        )
    )

    # 4. ESIMD SwiGLU (silu_and_mul) parity & bandwidth
    sm, sd = 4, 11008
    sw_in = torch.randn((sm, 2 * sd), dtype=torch.float16, device=dev) * 0.5
    sw_out = torch.empty((sm, sd), dtype=torch.float16, device=dev)
    sw_ref = F.silu(sw_in[:, :sd]) * sw_in[:, sd:]
    torch.ops._a7x0_C.esimd_silu_and_mul(sw_in, sw_out)
    torch.xpu.synchronize()
    err_sw = float((sw_out - sw_ref).abs().max().item())
    us_sw, host_us, device_us = _measure_xpu_kernel(
        lambda: torch.ops._a7x0_C.esimd_silu_and_mul(sw_in, sw_out),
        warmup,
        iters,
        torch,
    )
    bytes_sw = sm * 3 * sd * 2
    gbps_sw = bytes_sw / (us_sw * 1e3)
    results.append(
        KernelWorkloadResult(
            kernel="esimd_silu_and_mul",
            shape_desc=f"M={sm},D={sd},fp16",
            bytes_transferred=bytes_sw,
            theoretical_min_us=round(_theoretical_us(bytes_sw, peak), 3),
            measured_us=round(us_sw, 2),
            host_call_us=round(host_us, 2),
            device_elapsed_us=round(device_us, 2),
            effective_gbps=round(gbps_sw, 2),
            peak_bw_pct=round(100.0 * gbps_sw / peak, 1),
            max_abs_err=round(err_sw, 6),
            mode="live_xpu",
        )
    )

    # 5. ESIMD Rotary Embedding (NeoX) parity (Q & K) & bandwidth with unit-circle cos/sin
    rm_t, r_qh, r_kvh, r_d = 4, 32, 8, 128
    pos = torch.arange(rm_t, dtype=torch.long, device=dev)
    q_r = torch.randn((rm_t, r_qh, r_d), dtype=torch.float16, device=dev) * 0.2
    k_r = torch.randn((rm_t, r_kvh, r_d), dtype=torch.float16, device=dev) * 0.2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, r_d, 2, dtype=torch.float32, device=dev) / r_d))
    freqs = torch.outer(torch.arange(64, dtype=torch.float32, device=dev), inv_freq)
    cs = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(torch.float16).contiguous()

    cos_t = cs[pos, : r_d // 2].unsqueeze(1)
    sin_t = cs[pos, r_d // 2 :].unsqueeze(1)
    q0, q1 = q_r[..., : r_d // 2], q_r[..., r_d // 2 :]
    q_ref_out = torch.cat([q0 * cos_t - q1 * sin_t, q1 * cos_t + q0 * sin_t], dim=-1)
    k0, k1 = k_r[..., : r_d // 2], k_r[..., r_d // 2 :]
    k_ref_out = torch.cat([k0 * cos_t - k1 * sin_t, k1 * cos_t + k0 * sin_t], dim=-1)

    q_live = q_r.clone()
    k_live = k_r.clone()
    torch.ops._a7x0_C.esimd_rotary_embedding(pos, q_live, k_live, r_d, cs, True)
    torch.xpu.synchronize()
    err_rope = max(
        float((q_live - q_ref_out).abs().max().item()),
        float((k_live - k_ref_out).abs().max().item()),
    )
    q_bench = q_r.clone()
    k_bench = k_r.clone()
    us_rope, host_us, device_us = _measure_xpu_kernel(
        lambda: torch.ops._a7x0_C.esimd_rotary_embedding(
            pos, q_bench, k_bench, r_d, cs, True
        ),
        warmup,
        iters,
        torch,
    )
    bytes_rope = rm_t * 2 * (r_qh + r_kvh) * r_d * 2 + rm_t * r_d * 2
    gbps_rope = bytes_rope / (us_rope * 1e3)
    results.append(
        KernelWorkloadResult(
            kernel="esimd_rotary_embedding",
            shape_desc=f"M={rm_t},QH={r_qh},KVH={r_kvh},D={r_d},neox",
            bytes_transferred=bytes_rope,
            theoretical_min_us=round(_theoretical_us(bytes_rope, peak), 3),
            measured_us=round(us_rope, 2),
            host_call_us=round(host_us, 2),
            device_elapsed_us=round(device_us, 2),
            effective_gbps=round(gbps_rope, 2),
            peak_bw_pct=round(100.0 * gbps_rope / peak, 1),
            max_abs_err=round(err_rope, 6),
            mode="live_xpu",
        )
    )

    return sku, results


def format_markdown_report(sku: str, results: list[KernelWorkloadResult]) -> str:
    peak = SKU_PEAK_BANDWIDTH_GBPS.get(sku.upper(), 512.0)
    lines = [
        f"### vLLM-Intel-A7X0 Kernel Benchmark Report ({sku}, peak={peak:.0f} GB/s)",
        "",
        "| Kernel | Workload | Logical bytes | Roofline Min (us) | Sync (us) | Host call (us) | XPU interval (us) | BW (GB/s) | Peak % | Max Abs Err |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        meas = f"{r.measured_us:.2f}" if r.measured_us is not None else "n/a (sim)"
        host = f"{r.host_call_us:.2f}" if r.host_call_us is not None else "n/a"
        device = f"{r.device_elapsed_us:.2f}" if r.device_elapsed_us is not None else "n/a"
        gbps = f"{r.effective_gbps:.1f}" if r.effective_gbps is not None else "n/a"
        pct = f"{r.peak_bw_pct:.1f}%" if r.peak_bw_pct is not None else "n/a"
        err = f"{r.max_abs_err:.2e}" if r.max_abs_err is not None else "n/a"
        lines.append(
            f"| `{r.kernel}` | `{r.shape_desc}` | {r.bytes_transferred:,} | "
            f"{r.theoretical_min_us:.3f} | {meas} | {host} | {device} | {gbps} | {pct} | {err} |"
        )
    return "\n".join(lines)


def _parse_rms_shape(value: str) -> tuple[int, int]:
    try:
        rows, width = map(int, value.split("x"))
        if 1 <= rows <= 8 and width >= 16 and width % 8 == 0:
            return rows, width
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected MxK with M=1..8 and K>=16 divisible by 8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run analytical roofline simulation without requiring Arc GPU/PyTorch.",
    )
    parser.add_argument(
        "--sku",
        choices=["A770", "A750"],
        default="A770",
        help="Target SKU peak bandwidth model when using --simulate (default: A770).",
    )
    parser.add_argument("--rmsnorm-shape", action="append", type=_parse_rms_shape,
                        help="Benchmark this MxK for both RMSNorm operators (repeatable).")
    parser.add_argument("--fp16-shape", action="append", nargs=3, type=int, metavar=("M", "K", "N"),
                        help="Benchmark an observed FP16 GEMV shape (repeatable).")
    rms_mode = parser.add_mutually_exclusive_group()
    rms_mode.add_argument("--serial-rmsnorm", action="store_true",
                          help="Force serial RMSNorm for a live baseline.")
    rms_mode.add_argument("--parallel-rmsnorm", action="store_true",
                          help="Select the parallel kernel for the requested shapes with K>=1024.")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json", action="store_true", help="Emit JSON payload.")
    args = parser.parse_args(argv)

    if args.iters < 1:
        parser.error("--iters must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    shapes = args.rmsnorm_shape or DEFAULT_RMS_SHAPES
    fp16_shapes = args.fp16_shape or DEFAULT_FP16_SHAPES
    if any(not (1 <= m <= 4 and k > 0 and k % 32 == 0 and n > 0) for m, k, n in fp16_shapes):
        parser.error("FP16 GEMV requires M=1..4, K positive and divisible by 32, and N positive")
    if args.simulate and (args.parallel_rmsnorm or args.serial_rmsnorm):
        parser.error("RMSNorm dispatch overrides require a live XPU run")
    if args.serial_rmsnorm:
        os.environ["VLLM_A7X0_PARALLEL_RMSNORM_SHAPES"] = ""
    elif args.parallel_rmsnorm:
        os.environ["VLLM_A7X0_PARALLEL_RMSNORM_SHAPES"] = ",".join(
            f"{kind}:{rows}x{width}" for rows, width in shapes if width >= 1024
            for kind in ("rms", "fused")
        )
    if args.simulate:
        sku = args.sku
        results = build_standard_workloads(sku, shapes, fp16_shapes)
    else:
        try:
            sku, results = run_live_xpu_benchmarks(
                device_id=args.device_id, warmup=args.warmup, iters=args.iters,
                rms_shapes=shapes, fp16_shapes=fp16_shapes,
            )
        except Exception as exc:
            print(
                f"Live XPU benchmark failed: {exc}",
                file=sys.stderr,
            )
            return 2

    payload = {
        "sku": sku,
        "peak_bandwidth_gbps": SKU_PEAK_BANDWIDTH_GBPS.get(sku, 512.0),
        "results": [asdict(r) for r in results],
        "requested_parallel_rmsnorm_shapes": os.getenv("VLLM_A7X0_PARALLEL_RMSNORM_SHAPES"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_markdown_report(sku, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
