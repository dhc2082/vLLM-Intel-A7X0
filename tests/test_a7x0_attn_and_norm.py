# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 4: Triton DG2 GRF config, PagedAttention & ESIMD RMSNorm."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))
sys.path.insert(0, str(ROOT_DIR / "tests"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


class _MiniTensor:
    """Minimal numeric tensor stub for testing pure-Python RMSNorm fallback & routing."""

    def __init__(
        self,
        data: list[list[float]],
        dtype: str = "torch.float16",
        contiguous: bool = True,
    ) -> None:
        self._data = [[float(v) for v in row] for row in data]
        self.dtype = dtype
        self._contiguous = contiguous
        self.shape = (len(self._data), len(self._data[0]))
        self.ndim = 2

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def is_contiguous(self) -> bool:
        return self._contiguous

    def float(self) -> "_MiniTensor":
        return _MiniTensor(self._data, dtype="torch.float32", contiguous=self._contiguous)

    def to(self, dtype: str) -> "_MiniTensor":
        return _MiniTensor(self._data, dtype=dtype, contiguous=self._contiguous)

    def copy_(self, other: "_MiniTensor") -> None:
        self._data = [[float(v) for v in row] for row in other._data]

    def __add__(self, other: "_MiniTensor") -> "_MiniTensor":
        return _MiniTensor(
            [
                [a + b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._data, other._data)
            ],
            dtype=self.dtype,
        )

    def __mul__(self, other: Any) -> "_MiniTensor":
        if isinstance(other, _MiniTensor):
            if other.shape[1] == 1 and self.shape[1] > 1:
                return _MiniTensor(
                    [
                        [v * other._data[i][0] for v in row]
                        for i, row in enumerate(self._data)
                    ],
                    dtype=self.dtype,
                )
            return _MiniTensor(
                [
                    [a * b for a, b in zip(r1, r2)]
                    for r1, r2 in zip(self._data, other._data)
                ],
                dtype=self.dtype,
            )
        # 1D weight broadcast
        return _MiniTensor(
            [[a * float(b) for a, b in zip(r1, other)] for r1 in self._data],
            dtype=self.dtype,
        )

    def __add__(self, other: Any) -> "_MiniTensor":
        if isinstance(other, (int, float)):
            return _MiniTensor(
                [[v + float(other) for v in row] for row in self._data],
                dtype=self.dtype,
            )
        return _MiniTensor(
            [
                [a + b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._data, other._data)
            ],
            dtype=self.dtype,
        )

    def pow(self, exp: int) -> "_MiniTensor":
        return _MiniTensor(
            [[v**exp for v in row] for row in self._data],
            dtype=self.dtype,
        )

    def mean(self, dim: int = -1, keepdim: bool = True) -> "_MiniTensor":
        means = [[sum(row) / len(row)] for row in self._data]
        return _MiniTensor(means, dtype=self.dtype)


class _FakeAttnTensor:
    def __init__(self, shape: tuple[int, ...], dtype: str = "torch.float16") -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype


class TestA7X0AttnAndNorm(unittest.TestCase):
    def setUp(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps(
                    name="Intel(R) Arc(TM) A770 Graphics",
                    total_memory=16 * (1024**3),
                    max_compute_units=512,
                )
            ]
        )
        self._env_backup = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_triton_dg2_grf_configs_cover_all_head_dims(self) -> None:
        from vllm_intel_a7x0.triton_a7x0_config import (
            estimate_dg2_active_workgroups_per_xe_core,
            get_dg2_triton_attn_config,
        )

        # Decode head_size=128 stays narrow with 1 stage & 2 warps to stay <= 128 GRF
        dec_128 = get_dg2_triton_attn_config(
            head_size_padded=128, max_seqlen_q=1, is_3d=True
        )
        self.assertEqual(dec_128.num_stages, 1)
        self.assertEqual(dec_128.num_warps, 2)
        self.assertEqual(dec_128.tile_size, 16)

        # Prefill head_size=256 clamps warps=2, stages=1, block_m=16 at seq>=256
        pre_256 = get_dg2_triton_attn_config(
            head_size_padded=256, max_seqlen_q=512, is_3d=False
        )
        self.assertEqual(pre_256.num_stages, 1)
        self.assertEqual(pre_256.num_warps, 2)
        self.assertEqual(pre_256.block_m, 16)

        # FP8 KV cache forces TILE_SIZE >= 32
        fp8_cfg = get_dg2_triton_attn_config(
            head_size_padded=128, max_seqlen_q=1, is_3d=False, is_fp8_kv=True
        )
        self.assertGreaterEqual(fp8_cfg.tile_size, 32)
        self.assertEqual(fp8_cfg.num_stages, 1)

        # A750 (28 Xe-cores) vs A770 (32 Xe-cores) wave estimate
        self.assertGreater(
            estimate_dg2_active_workgroups_per_xe_core(2, 8, xe_cores=28),
            estimate_dg2_active_workgroups_per_xe_core(2, 8, xe_cores=32),
        )

    def test_paged_attn_decode_gating_and_invocation(self) -> None:
        import torch
        from vllm_intel_a7x0.paged_attn_a7x0 import (
            a7x0_paged_attn_decode,
            should_use_custom_paged_attn,
        )

        calls: list[tuple[Any, ...]] = []
        torch.ops._a7x0_C = types.SimpleNamespace(
            paged_attn_decode=lambda q, k, v, bt, sl, out, scale, softcap, sw: (
                calls.append((q, k, v, bt, sl, out, scale, softcap, sw)) or out
            )
        )

        q = _FakeAttnTensor((2, 32, 128), dtype=torch.float16)
        k = _FakeAttnTensor((16, 16, 8, 128), dtype=torch.float16)
        v = _FakeAttnTensor((16, 16, 8, 128), dtype=torch.float16)
        bt = _FakeAttnTensor((2, 4), dtype="torch.int32")
        sl = _FakeAttnTensor((2,), dtype="torch.int32")
        out = _FakeAttnTensor((2, 32, 128), dtype=torch.float16)

        # Disabled by default (TRITON_ATTN is primary unless opted in)
        os.environ.pop("VLLM_A7X0_USE_CUSTOM_ATTN", None)
        self.assertFalse(should_use_custom_paged_attn(q, k, max_seqlen_q=1))

        # Enabled -> accepts FP16 decode NHD
        os.environ["VLLM_A7X0_USE_CUSTOM_ATTN"] = "1"
        self.assertTrue(should_use_custom_paged_attn(q, k, max_seqlen_q=1))

        # Rejects prefill, sinks, ALiBi, FP8, head_size > 256
        self.assertFalse(should_use_custom_paged_attn(q, k, max_seqlen_q=64))
        self.assertFalse(
            should_use_custom_paged_attn(q, k, max_seqlen_q=1, use_sinks=True)
        )
        self.assertFalse(
            should_use_custom_paged_attn(q, k, max_seqlen_q=1, use_alibi=True)
        )
        self.assertFalse(
            should_use_custom_paged_attn(q, k, max_seqlen_q=1, kv_quant_enabled=True)
        )
        big_q = _FakeAttnTensor((2, 16, 512), dtype=torch.float16)
        self.assertFalse(should_use_custom_paged_attn(big_q, k, max_seqlen_q=1))

        ret = a7x0_paged_attn_decode(
            q, k, v, bt, sl, out, softcap=50.0, sliding_window=1024
        )
        self.assertIs(ret, out)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0][6], 1.0 / math.sqrt(128))
        self.assertEqual(calls[0][7], 50.0)
        self.assertEqual(calls[0][8], 1024)

    def test_esimd_rmsnorm_routing_and_math_fallback(self) -> None:
        import torch
        from vllm_intel_a7x0.ops_routing import (
            a7x0_fused_add_rms_norm,
            a7x0_rms_norm,
            select_rmsnorm_backend,
        )

        # Without compiled _a7x0_C -> native_rmsnorm fallback
        self.assertEqual(select_rmsnorm_backend(1, 4096), "native_rmsnorm")

        orig_rsqrt = getattr(torch, "rsqrt", None)
        orig_empty_like = getattr(torch, "empty_like", None)
        try:
            torch.rsqrt = lambda t: _MiniTensor(
                [[1.0 / math.sqrt(v) for v in row] for row in t._data],
                dtype=t.dtype,
            )
            torch.empty_like = lambda t: _MiniTensor(
                [[0.0] * t.shape[1] for _ in range(t.shape[0])],
                dtype=t.dtype,
            )

            h = _MiniTensor([[1.0, 1.0, 1.0, 1.0] * 4], dtype=torch.float16)
            r = _MiniTensor([[1.0, 1.0, 1.0, 1.0] * 4], dtype=torch.float16)
            w = [1.0] * 16
            normed, res = a7x0_fused_add_rms_norm(h, r, w, eps=0.0)
            self.assertEqual(len(normed._data[0]), 16)
            self.assertAlmostEqual(res._data[0][0], 2.0, places=5)
            self.assertAlmostEqual(normed._data[0][0], 1.0, places=5)

            norm_only = a7x0_rms_norm(r, w, eps=0.0)
            self.assertAlmostEqual(norm_only._data[0][0], 1.0, places=5)

            # Attach native _a7x0_C rmsnorm ops -> decode M<=8 routes to ESIMD
            esimd_calls: list[Any] = []
            norm_calls: list[Any] = []
            torch.ops._a7x0_C = types.SimpleNamespace(
                esimd_fused_add_rmsnorm=lambda hs, res, weight, eps: (
                    esimd_calls.append((hs, res, weight, eps)) or hs
                ),
                esimd_rmsnorm=lambda x, weight, out, eps: (
                    norm_calls.append((x, weight, out, eps)) or out
                ),
            )
            self.assertEqual(select_rmsnorm_backend(1, 3584), "a7x0_esimd_rmsnorm")
            self.assertEqual(select_rmsnorm_backend(8, 2048), "a7x0_esimd_rmsnorm")
            self.assertEqual(select_rmsnorm_backend(9, 2048), "native_rmsnorm")
            self.assertEqual(select_rmsnorm_backend(1, 8), "native_rmsnorm")

            a7x0_fused_add_rms_norm(h, r, w, eps=1e-6)
            a7x0_rms_norm(r, w, eps=1e-5)
            self.assertEqual(len(esimd_calls), 1)
            self.assertEqual(esimd_calls[0][3], 1e-6)
            self.assertEqual(len(norm_calls), 1)
            self.assertEqual(norm_calls[0][3], 1e-5)
        finally:
            if orig_rsqrt is None and hasattr(torch, "rsqrt"):
                delattr(torch, "rsqrt")
            elif orig_rsqrt is not None:
                torch.rsqrt = orig_rsqrt
            if orig_empty_like is None and hasattr(torch, "empty_like"):
                delattr(torch, "empty_like")
            elif orig_empty_like is not None:
                torch.empty_like = orig_empty_like


if __name__ == "__main__":
    unittest.main()
