from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm, isolated_os_environ


class _AlignedTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str,
        device: str = "xpu:0",
        *,
        ptr: int = 4096,
        contig: bool = True,
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._ptr = ptr
        self._contig = contig
        if strides is not None:
            self._strides = tuple(strides)
        else:
            st = []
            acc = 1
            for d in reversed(self.shape):
                st.append(acc)
                acc *= d
            self._strides = tuple(reversed(st))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        tot = 1
        for d in self.shape:
            tot *= d
        return tot

    def is_contiguous(self) -> bool:
        return self._contig

    def stride(self) -> tuple[int, ...]:
        return self._strides

    def data_ptr(self) -> int:
        return self._ptr

    def contiguous(self) -> "_AlignedTensor":
        if self._contig:
            return self
        return _AlignedTensor(self.shape, self.dtype, self.device, ptr=4096, contig=True)

    def view(self, new_dtype: str) -> "_AlignedTensor":
        if self.dtype == "torch.int32" and new_dtype == "torch.uint8":
            return _AlignedTensor(
                (*self.shape[:-1], self.shape[-1] * 4),
                new_dtype,
                self.device,
                ptr=self._ptr,
                contig=self._contig,
            )
        return _AlignedTensor(self.shape, new_dtype, self.device, ptr=self._ptr, contig=self._contig)

    def t(self) -> "_AlignedTensor":
        assert len(self.shape) == 2
        return _AlignedTensor(
            (self.shape[1], self.shape[0]),
            self.dtype,
            self.device,
            ptr=self._ptr,
            contig=False,
        )

    def to(self, dtype: str) -> "_AlignedTensor":
        return _AlignedTensor(self.shape, dtype, self.device, ptr=self._ptr, contig=True)


class _MiniDataTensor:
    """Pure-Python tensor supporting elementwise shift/mask/pad/transpose for ZP tests."""

    def __init__(self, rows: list[list[int]] | list[int], dtype: str = "torch.int32", device: str = "xpu:0") -> None:
        self.data = rows
        self.dtype = dtype
        self.device = device
        self.shape = self._infer_shape(rows)

    @staticmethod
    def _infer_shape(obj) -> tuple[int, ...]:
        if isinstance(obj, list):
            if not obj:
                return (0,)
            return (len(obj), *_MiniDataTensor._infer_shape(obj[0]))
        return ()

    def unsqueeze(self, dim: int) -> "_MiniDataTensor":
        assert dim == -1
        return _MiniDataTensor([[ [val] for val in row ] for row in self.data], self.dtype, self.device)

    def __rshift__(self, other: "_MiniDataTensor") -> "_MiniDataTensor":
        shifts = other.data
        out = [
            [[cell[0] >> s for s in shifts] for cell in row]
            for row in self.data
        ]
        return _MiniDataTensor(out, self.dtype, self.device)

    def __and__(self, mask: int) -> "_MiniDataTensor":
        if isinstance(self.data[0][0], list):
            out = [[[v & mask for v in cell] for cell in row] for row in self.data]
        else:
            out = [[v & mask for v in row] for row in self.data]
        return _MiniDataTensor(out, self.dtype, self.device)

    def reshape(self, d0: int, d1: int) -> "_MiniDataTensor":
        assert d0 == len(self.data) and d1 == -1
        out = []
        for row in self.data:
            flat = []
            for cell in row:
                flat.extend(cell)
            out.append(flat)
        return _MiniDataTensor(out, self.dtype, self.device)

    def __getitem__(self, item):
        r_slice, c_slice = item
        rows = self.data[r_slice]
        return _MiniDataTensor([r[c_slice] for r in rows], self.dtype, self.device)

    def t(self) -> "_MiniDataTensor":
        n_rows = len(self.data)
        n_cols = len(self.data[0])
        return _MiniDataTensor(
            [[self.data[r][c] for r in range(n_rows)] for c in range(n_cols)],
            self.dtype,
            self.device,
        )

    def contiguous(self) -> "_MiniDataTensor":
        return self

    def to(self, dtype: str) -> "_MiniDataTensor":
        return _MiniDataTensor([list(r) for r in self.data], dtype, self.device)

    def __lshift__(self, shift: int) -> "_MiniDataTensor":
        return _MiniDataTensor([[v << shift for v in r] for r in self.data], self.dtype, self.device)

    def __or__(self, other: "_MiniDataTensor") -> "_MiniDataTensor":
        return _MiniDataTensor(
            [[a | b for a, b in zip(r1, r2)] for r1, r2 in zip(self.data, other.data)],
            self.dtype,
            self.device,
        )


class TestStageCReviewFixes(unittest.TestCase):
    def test_register_all_a7x0_ops_oot_keys_rope_wna16_and_isolation(self) -> None:
        install_mock_torch_and_vllm()
        with isolated_os_environ():
            import torch
            import vllm.model_executor.custom_op as custom_op_mod
            from vllm.model_executor.kernels.linear.mixed_precision.xpu import (
                XPUwNa16LinearKernel,
            )
            from vllm.model_executor.layers.activation import SiluAndMul
            from vllm.model_executor.layers.layernorm import RMSNorm
            from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
            import vllm.utils.torch_utils as torch_utils_mod
            import vllm.v1.worker.xpu_model_runner as xpu_runner_mod
            import vllm.envs as vllm_envs
            import vllm_intel_a7x0.ops_routing as ops_routing

            calls: list[tuple[str, Any]] = []
            torch.ops._a7x0_C = types.SimpleNamespace(
                esimd_silu_and_mul=lambda x, out: calls.append(("silu_mul", x.shape)) or out,
                esimd_rmsnorm=lambda x, w, out, eps: calls.append(("rmsnorm", x.shape)) or out,
                esimd_fused_add_rmsnorm=lambda x, r, w, eps: calls.append(("fused_rmsnorm", x.shape)),
                esimd_rotary_embedding=lambda p, q, k, hs, cs, neox: calls.append(("rope", (p.shape[0], hs, neox))),
                esimd_gemv_w4a16=lambda *a: None,
            )
            orig_empty = getattr(torch, "empty", None)
            orig_empty_like = getattr(torch, "empty_like", None)
            torch.empty = lambda shape, dtype=None, device=None: _AlignedTensor(shape, dtype or torch.float16, device or "xpu:0")
            torch.empty_like = lambda t: _AlignedTensor(t.shape, t.dtype, t.device)
            try:
                ops_routing.register_all_a7x0_ops()
                self.assertTrue(ops_routing._ROUTING_REGISTERED)

                self.assertIn("SiluAndMul", custom_op_mod.op_registry_oot)
                self.assertIn("RMSNorm", custom_op_mod.op_registry_oot)
                self.assertNotIn("silu_and_mul", custom_op_mod.op_registry_oot)
                self.assertNotIn("rms_norm", custom_op_mod.op_registry_oot)
                self.assertEqual(custom_op_mod.op_registry_oot["SiluAndMul"].name, "silu_and_mul")
                self.assertEqual(custom_op_mod.op_registry_oot["RMSNorm"].name, "rms_norm")

                act = SiluAndMul()
                self.assertEqual(type(act).__name__, "SiluAndMulA7X0")
                act.forward_xpu(_AlignedTensor((2, 32), torch.float16))
                self.assertEqual(calls[-1], ("silu_mul", (2, 32)))
                fb_act = act.forward_xpu(_AlignedTensor((16, 32), torch.float16))
                self.assertEqual(fb_act[0], "xpu_silu_and_mul")

                norm = RMSNorm(16)
                self.assertEqual(type(norm).__name__, "RMSNormA7X0")
                x = _AlignedTensor((2, 16), torch.float16)
                residual = _AlignedTensor((2, 16), torch.float16)
                with patch.object(ops_routing, "select_rmsnorm_backend",
                                  wraps=ops_routing.select_rmsnorm_backend) as select:
                    norm.forward_xpu(x)
                    self.assertEqual(calls[-1], ("rmsnorm", (2, 16)))
                    self.assertEqual(norm.forward_xpu(x, residual), (x, residual))
                    self.assertEqual(calls[-1], ("fused_rmsnorm", (2, 16)))
                    self.assertEqual(norm.forward_xpu(_AlignedTensor((9, 16), torch.float16))[0],
                                     "xpu_rms_norm")
                    self.assertEqual(select.call_count, 2)

                vllm_envs.VLLM_BATCH_INVARIANT = True
                fb_norm = norm.forward_xpu(_AlignedTensor((2, 16), torch.float16))
                self.assertEqual(fb_norm[0], "xpu_rms_norm")
                vllm_envs.VLLM_BATCH_INVARIANT = False

                self.assertTrue(getattr(RotaryEmbedding.forward_xpu, "_is_a7x0_wrapped", False))
                cs_cache = _AlignedTensor((128, 64), torch.float16)
                rope = RotaryEmbedding(
                    head_size=64,
                    rotary_dim=64,
                    is_neox_style=True,
                    dtype=torch.float16,
                    cos_sin_cache=cs_cache,
                )
                pos = _AlignedTensor((2,), torch.int32)
                q_ok = _AlignedTensor((2, 8, 64), torch.float16)
                k_ok = _AlignedTensor((2, 2, 64), torch.float16)
                rope.forward_xpu(pos, q_ok, k_ok)
                self.assertEqual(calls[-1], ("rope", (2, 64, True)))

                q_bad_stride = _AlignedTensor((2, 8, 64), torch.float16, strides=(513, 64, 1))
                fb_rope = rope.forward_xpu(pos, q_bad_stride, k_ok)
                self.assertEqual(fb_rope[0], "orig_rope_xpu")

                rope_bad_dim = RotaryEmbedding(
                    head_size=64,
                    rotary_dim=40,
                    is_neox_style=True,
                    dtype=torch.float16,
                    cos_sin_cache=cs_cache,
                )
                fb_rope_dim = rope_bad_dim.forward_xpu(pos, q_ok, k_ok)
                self.assertEqual(fb_rope_dim[0], "orig_rope_xpu")

                self.assertFalse(torch_utils_mod.supports_xpu_graph())
                self.assertFalse(xpu_runner_mod.supports_xpu_graph())
                os.environ["VLLM_A7X0_ENABLE_XPU_GRAPH"] = "1"
                self.assertTrue(torch_utils_mod.supports_xpu_graph())
                self.assertTrue(xpu_runner_mod.supports_xpu_graph())

                kernel = XPUwNa16LinearKernel(group_size=128, zero_points=False)
                layer = types.SimpleNamespace(
                    w_q=_AlignedTensor((64, 16), torch.int32),
                    w_s=_AlignedTensor((1, 64), torch.float16),
                    w_zp=None,
                )
                kernel.process_weights_after_loading(layer)
                self.assertTrue(getattr(layer, "_orig_processed", False))
                self.assertTrue(hasattr(layer, "_a7x0_esimd_w4a16_cache"))

                class FakeTensor:
                    shape = (64, 16)
                    dtype = torch.int32
                    device = "xpu:0"

                    def is_contiguous(self):
                        return True

                    def dim(self):
                        return 2

                fake_layer = types.SimpleNamespace(
                    w_q=FakeTensor(),
                    w_s=_AlignedTensor((1, 64), torch.float16),
                    w_zp=None,
                )
                kernel.process_weights_after_loading(fake_layer)
                self.assertFalse(hasattr(fake_layer, "_a7x0_esimd_w4a16_cache"))

                # Subsequent install_mock_torch_and_vllm() must cleanly reset registries
                install_mock_torch_and_vllm()
                self.assertEqual(custom_op_mod.op_registry_oot, {})
                self.assertFalse(ops_routing._ROUTING_REGISTERED)
                self.assertIsNone(torch.accelerator.get_memory_info)
            finally:
                if orig_empty is None:
                    delattr(torch, "empty")
                else:
                    torch.empty = orig_empty
                if orig_empty_like is None:
                    delattr(torch, "empty_like")
                else:
                    torch.empty_like = orig_empty_like

    def test_unpack_n_packed_zp_to_k_packed_bit_exact(self) -> None:
        install_mock_torch_and_vllm()
        import torch
        import torch.nn.functional as F
        from vllm_intel_a7x0.linear_dispatch import unpack_n_packed_zp_to_k_packed

        orig_arange = getattr(torch, "arange", None)
        orig_pad = F.pad
        torch.arange = lambda start, end, step=1, dtype="torch.int32", device="xpu:0": _MiniDataTensor(
            list(range(start, end, step)), dtype=dtype, device=device
        )

        def _pad(t: _MiniDataTensor, pad, value=0):
            assert pad == (0, 1)
            return _MiniDataTensor([r + [value] for r in t.data], t.dtype, t.device)

        F.pad = _pad
        try:
            # 1) Even n_groups=4 with N=10 (non-multiple-of-8 N across two int32 words)
            zp_truth = [
                [(g * 3 + n) & 0xF for n in range(10)]
                for g in range(4)
            ]
            packed_rows = []
            for g in range(4):
                w0 = sum((zp_truth[g][i] & 0xF) << (4 * i) for i in range(8))
                w1 = sum((zp_truth[g][8 + i] & 0xF) << (4 * i) for i in range(2))
                packed_rows.append([w0, w1])

            out_even = unpack_n_packed_zp_to_k_packed(_MiniDataTensor(packed_rows), n=10)
            self.assertEqual(out_even.shape, (10, 2))
            for n_idx in range(10):
                for gk in range(2):
                    expected_byte = (zp_truth[2 * gk][n_idx] & 0xF) | (
                        (zp_truth[2 * gk + 1][n_idx] & 0xF) << 4
                    )
                    self.assertEqual(out_even.data[n_idx][gk], expected_byte)

            # 2) Odd n_groups=3 with N=8 verifies zero padding in final high nibble
            zp_odd = [[(g + 2 * n + 1) & 0xF for n in range(8)] for g in range(3)]
            packed_odd = [
                [sum((zp_odd[g][i] & 0xF) << (4 * i) for i in range(8))]
                for g in range(3)
            ]
            out_odd = unpack_n_packed_zp_to_k_packed(_MiniDataTensor(packed_odd), n=8)
            self.assertEqual(out_odd.shape, (8, 2))
            for n_idx in range(8):
                self.assertEqual(
                    out_odd.data[n_idx][0],
                    (zp_odd[0][n_idx] & 0xF) | ((zp_odd[1][n_idx] & 0xF) << 4),
                )
                self.assertEqual(out_odd.data[n_idx][1], zp_odd[2][n_idx] & 0xF)
        finally:
            if orig_arange is None:
                delattr(torch, "arange")
            else:
                torch.arange = orig_arange
            F.pad = orig_pad

    def test_install_a7x0_memory_accounting_contracts(self) -> None:
        install_mock_torch_and_vllm()
        import torch
        from vllm_intel_a7x0.platform import install_a7x0_memory_accounting

        seen_devs: list[int] = []
        torch.accelerator.get_memory_info = lambda dev=None: (5 * 1024**3, 7 * 1024**3)
        torch.xpu.mem_get_info = lambda idx=0: (
            seen_devs.append(idx) or (4 * 1024**3, 8 * 1024**3)
        )

        install_a7x0_memory_accounting()
        self.assertTrue(getattr(torch.accelerator.get_memory_info, "_is_a7x0_wrapped", False))
        # Idempotent second install
        wrapped_fn = torch.accelerator.get_memory_info
        install_a7x0_memory_accounting()
        self.assertIs(torch.accelerator.get_memory_info, wrapped_fn)

        self.assertEqual(torch.accelerator.get_memory_info(None), (4 * 1024**3, 8 * 1024**3))
        self.assertEqual(torch.accelerator.get_memory_info("xpu:1"), (4 * 1024**3, 8 * 1024**3))
        self.assertEqual(
            torch.accelerator.get_memory_info(types.SimpleNamespace(type="xpu", index=0)),
            (4 * 1024**3, 8 * 1024**3),
        )
        self.assertEqual(seen_devs, [0, 1, 0])

        with self.assertRaises(RuntimeError):
            torch.accelerator.get_memory_info("cuda:0")
        with self.assertRaises(RuntimeError):
            torch.accelerator.get_memory_info("xpu:bad")
        with self.assertRaises(ValueError):
            torch.accelerator.get_memory_info(-1)
        with self.assertRaises(TypeError):
            torch.accelerator.get_memory_info(True)

        # Issue #10: Linux i915 reports free == total (7.94 GiB) even after 4.49 GiB weights load
        a750_total = int(7.94 * 1024**3)
        weights_used = int(4.49 * 1024**3)
        torch.accelerator.get_memory_info = None
        torch.xpu.mem_get_info = lambda idx=0: (a750_total, a750_total)
        torch.xpu.memory_reserved = lambda idx=0: weights_used
        torch.xpu.memory_allocated = lambda idx=0: weights_used
        try:
            install_a7x0_memory_accounting()
            # Before clamping regression existed, this returned 7.94 GiB free -> 6.64 GiB OOM
            free_after, total_after = torch.accelerator.get_memory_info(0)
            self.assertEqual(total_after, a750_total)
            self.assertEqual(free_after, a750_total - weights_used)

            # L0 reports smaller headroom total than native, both free == total on i915
            torch.accelerator.get_memory_info = None
            l0_total = int(7.54 * 1024**3)
            l0_calls: list[int] = []
            torch.accelerator.get_memory_info = lambda dev=None: (
                l0_calls.append(1) or (l0_total, l0_total)
            )
            install_a7x0_memory_accounting()
            free_l0, total_l0 = torch.accelerator.get_memory_info(0)
            self.assertEqual(total_l0, a750_total)
            # Clamping L0 pair against its own total prevents undercounting consumption
            self.assertEqual(free_l0, l0_total - weights_used)

            # Under xe KMD where driver already reports smaller free, do not double-count
            xe_free = int(3.00 * 1024**3)
            torch.accelerator.get_memory_info = None
            torch.xpu.mem_get_info = lambda idx=0: (xe_free, a750_total)
            install_a7x0_memory_accounting()
            free_xe, total_xe = torch.accelerator.get_memory_info(0)
            self.assertEqual((free_xe, total_xe), (xe_free, a750_total))

            # PCI device_id fallback (0x56A1) when driver omits marketing string
            from vllm_intel_a7x0.device_detect import is_arc_a7x0_device

            install_mock_torch_and_vllm(
                [
                    FakeXPUProps(
                        name="Intel(R) Graphics",
                        total_memory=a750_total,
                        max_compute_units=448,
                    )
                ]
            )
            torch.xpu.get_device_properties(0).device_id = 0x56A1
            self.assertTrue(is_arc_a7x0_device(0))
        finally:
            for attr in ("memory_reserved", "memory_allocated"):
                if hasattr(torch.xpu, attr):
                    delattr(torch.xpu, attr)

    def test_a7x0_attention_backend_and_head_size_v_guard(self) -> None:
        install_mock_torch_and_vllm()
        with isolated_os_environ({"VLLM_A7X0_USE_CUSTOM_ATTN": "1"}):
            import torch
            import vllm_intel_a7x0.paged_attn_a7x0 as pa

            self.assertIsNotNone(pa.A7X0AttentionBackend)
            self.assertEqual(pa.A7X0AttentionBackend.get_name(), "TRITON_ATTN")
            self.assertIs(pa.A7X0AttentionBackend.get_impl_cls(), pa.A7X0AttentionImpl)

            pa_calls: list[tuple[Any, ...]] = []
            torch.ops._a7x0_C = types.SimpleNamespace(
                paged_attn_decode=lambda q, kc, vc, bt, sl, out, sc, cap, sw: pa_calls.append(
                    (q.shape, kc.shape, sc)
                )
            )

            class _FakeKVCache:
                def __init__(self, shape: tuple[int, ...]) -> None:
                    self.shape = shape
                    self.dtype = torch.float16

                def transpose(self, a: int, b: int) -> "_FakeKVCache":
                    s = list(self.shape)
                    s[a], s[b] = s[b], s[a]
                    return _FakeKVCache(tuple(s))

                def split(self, size: int, dim: int = -1):
                    s = list(self.shape)
                    s[dim] = size
                    return _FakeTensor(tuple(s), torch.float16), _FakeTensor(tuple(s), torch.float16)

            class _FakeTensor:
                def __init__(self, shape: tuple[int, ...], dtype: str) -> None:
                    self.shape = shape
                    self.dtype = dtype

                @property
                def ndim(self) -> int:
                    return len(self.shape)

                def __getitem__(self, item):
                    return self

            impl = pa.A7X0AttentionImpl()
            meta = types.SimpleNamespace(
                max_query_len=1,
                rswa_window=None,
                mm_prefix_range_tensor=None,
                causal=True,
                num_actual_tokens=2,
                seq_lens=_FakeTensor((2,), torch.int32),
                block_table=_FakeTensor((2, 4), torch.int32),
            )
            q = _FakeTensor((2, 8, 128), torch.float16)
            out = _FakeTensor((2, 8, 128), torch.float16)

            res_custom = impl.forward(
                layer=None,
                query=q,
                key=q,
                value=q,
                kv_cache=_FakeKVCache((2, 16, 8, 256)),
                attn_metadata=meta,
                output=out,
            )
            self.assertIs(res_custom, out)
            self.assertEqual(len(pa_calls), 1)

            # Asymmetric kv_cache width != 2 * head_size falls back to TritonAttentionImpl
            res_asym = impl.forward(
                layer=None,
                query=q,
                key=q,
                value=q,
                kv_cache=_FakeKVCache((2, 16, 8, 192)),
                attn_metadata=meta,
                output=out,
            )
            self.assertEqual(res_asym[0], "triton_fallback")

            # head_size_v != head_size falls back cleanly
            impl.head_size_v = 64
            res_hsv = impl.forward(
                layer=None,
                query=q,
                key=q,
                value=q,
                kv_cache=_FakeKVCache((2, 16, 8, 256)),
                attn_metadata=meta,
                output=out,
            )
            self.assertEqual(res_hsv[0], "triton_fallback")

    def test_cli_pre_model_flags_dedup_missing_layers_and_validation(self) -> None:
        install_mock_torch_and_vllm([])
        from vllm_intel_a7x0.cli import (
            _extract_model_and_extra_serve_args,
            _merge_serve_flags,
            build_launch_spec,
            main as cli_main,
            plan_model_deployment,
        )

        # Positive validation
        for bad_kw in (
            {"params_b": 0},
            {"params_b": 7, "layers": 0},
            {"params_b": 7, "kv_heads": 0},
            {"params_b": 7, "head_dim": -1},
            {"params_b": 7, "context_len": 0},
        ):
            with self.assertRaises(ValueError):
                plan_model_deployment(**bad_kw, sku_preset="A770-16G")

        # Offline fallback warning when no GPU and no --sku
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            plan_model_deployment(params_b=7, quant="w4a16")
        self.assertIn("Assuming A770-16G".lower(), stderr_buf.getvalue().lower())

        # Mixed topology without --layers must NOT hardcode 32-layer VLLM_PP_LAYER_PARTITION
        with isolated_os_environ(clear_keys=("VLLM_PP_LAYER_PARTITION",)):
            env_no_layers, _ = build_launch_spec(
                model="Qwen/Test",
                sku_preset="A770-16G+A750-8G",
                layers=None,
            )
            self.assertNotIn("VLLM_PP_LAYER_PARTITION", env_no_layers)

            env_with_layers, _ = build_launch_spec(
                model="Qwen/Test",
                sku_preset="A770-16G+A750-8G",
                layers=48,
            )
            self.assertIn("VLLM_PP_LAYER_PARTITION", env_with_layers)
            parts = [int(x) for x in env_with_layers["VLLM_PP_LAYER_PARTITION"].split(",")]
            self.assertEqual(sum(parts), 48)

        # Pre-model flags & --model / --model= extraction
        self.assertEqual(
            _extract_model_and_extra_serve_args(["--dtype", "half", "Qwen/A", "--port", "8000"]),
            ("Qwen/A", ["--dtype", "half", "--port", "8000"]),
        )
        self.assertEqual(
            _extract_model_and_extra_serve_args(["--trust-remote-code", "--model=Qwen/B"]),
            ("Qwen/B", ["--trust-remote-code"]),
        )

        merged = _merge_serve_flags(
            ["vllm", "serve", "M", "--dtype", "float16", "--max-model-len", "8192"],
            ["--max-model-len", "4096"],
        )
        self.assertEqual(merged.count("--max-model-len"), 1)
        self.assertEqual(merged[merged.index("--max-model-len") + 1], "4096")

        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            rc = cli_main(
                [
                    "serve",
                    "--sku",
                    "2xA770-16G",
                    "--dry-run",
                    "--max-model-len",
                    "4096",
                    "Qwen/PreModel",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(stdout_buf.getvalue())
        self.assertIn("Qwen/PreModel", payload["command"])
        self.assertEqual(payload["command"].count("--max-model-len"), 1)

    def test_doctor_dual_a750_and_main_argv_none(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
            ]
        )
        from vllm_intel_a7x0.doctor import diagnose_a7x0_environment, main as doctor_main

        rep = diagnose_a7x0_environment(sysfs_root="/nonexistent_sysfs")
        self.assertIn("--tensor-parallel-size 2", rep["recommended_command"])
        self.assertIn("--max-model-len 4096", rep["recommended_command"])
        self.assertIn("--gpu-memory-utilization 0.90", rep["recommended_command"])
        self.assertIn("VLLM_XPU_FORCE_N_CONTIG_WEIGHT", rep["env"])

        orig_argv = list(sys.argv)
        buf = io.StringIO()
        try:
            sys.argv = ["doctor", "--json"]
            with redirect_stdout(buf):
                rc = doctor_main()
            self.assertEqual(rc, 0)
        finally:
            sys.argv = orig_argv
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["device_count"], 2)

    def test_device_detect_igpu_filtering_and_xe_core_units(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
                FakeXPUProps("Intel(R) UHD Graphics 770", 4 * (1024**3), 32),
            ]
        )
        from vllm_intel_a7x0.device_detect import classify_a7x0_device, get_a7x0_topology_info

        topo = get_a7x0_topology_info()
        self.assertEqual(len(topo.devices), 2)
        self.assertTrue(all(d.sku != "NON_A7X0" for d in topo.devices))
        self.assertTrue(any("ZE_AFFINITY_MASK=0,1" in w for w in topo.warnings))

        # Generic DG2 strings where runtime reports Xe-cores directly (28 / 32)
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Graphics [0x56a1]", 8 * (1024**3), 28),
                FakeXPUProps("Intel(R) Graphics [0x56a0]", 16 * (1024**3), 32),
            ]
        )
        d0 = classify_a7x0_device(0)
        d1 = classify_a7x0_device(1)
        self.assertEqual((d0.sku, d0.xe_cores, d0.max_compute_units), ("A750-8G", 28, 448))
        self.assertEqual((d1.sku, d1.xe_cores, d1.max_compute_units), ("A770-16G", 32, 512))

    def test_multi_gpu_affinity_prefetch_pp_remainder_and_tpxpp(self) -> None:
        from vllm_intel_a7x0.device_detect import A7X0DeviceInfo
        from vllm_intel_a7x0.multi_gpu import (
            _parse_pci_lmem_bar_bytes,
            compute_heterogeneous_pp_partition,
            probe_pcie_rebar_and_driver,
            resolve_model_num_hidden_layers,
        )

        # Prefetchable BAR2 (0x2200) must beat non-prefetchable larger BAR0 (0x200)
        res_txt = (
            "0x0000000100000000 0x00000005ffffffff 0x0000000000000200\n"
            "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
            "0x0000000040000000 0x000000004fffffff 0x0000000000002200\n"
        )
        self.assertEqual(_parse_pci_lmem_bar_bytes(res_txt), 256 * 1024 * 1024)

        # probe_pcie_rebar_and_driver honors ZE_AFFINITY_MASK by index and by BDF
        with tempfile.TemporaryDirectory() as tmpdir:
            pci_root = Path(tmpdir) / "bus" / "pci" / "devices"
            for bdf, dev_id, bar2_sz in (
                ("0000:03:00.0", "0x56a1", 256 * 1024 * 1024),
                ("0000:04:00.0", "0x56a0", 16 * (1024**3)),
            ):
                d = pci_root / bdf
                d.mkdir(parents=True, exist_ok=True)
                (d / "vendor").write_text("0x8086\n", encoding="utf-8")
                (d / "device").write_text(dev_id + "\n", encoding="utf-8")
                (d / "resource").write_text(
                    "0x00000000 0x00ffffff 0x00000200\n"
                    "0x00000000 0x00000000 0x00000000\n"
                    f"0x4000000000 {hex(0x4000000000 + bar2_sz - 1)} 0x0004220c\n",
                    encoding="utf-8",
                )
            with isolated_os_environ({"ZE_AFFINITY_MASK": "1"}):
                rep_idx = probe_pcie_rebar_and_driver(sysfs_root=tmpdir)
                self.assertEqual(len(rep_idx.devices), 1)
                self.assertEqual(rep_idx.devices[0].pci_bdf, "0000:04:00.0")
                self.assertTrue(rep_idx.all_rebar_enabled)
            with isolated_os_environ({"ZE_AFFINITY_MASK": "0000:04:00.0"}):
                rep_bdf = probe_pcie_rebar_and_driver(sysfs_root=tmpdir)
                self.assertEqual(len(rep_bdf.devices), 1)
                self.assertTrue(rep_bdf.all_rebar_enabled)

        # Homogeneous pp_size > 2 assigns extra remainder layer to middle stage
        homo_3 = [
            A7X0DeviceInfo(i, "Arc A770", "A770-16G", 32, 512, 16 * (1024**3))
            for i in range(3)
        ]
        self.assertEqual(compute_heterogeneous_pp_partition(13, homo_3), "4,5,4")

        # resolve_model_num_hidden_layers prefers get_total_num_hidden_layers()
        mcfg = types.SimpleNamespace(
            get_total_num_hidden_layers=lambda: 36,
            hf_config=types.SimpleNamespace(num_hidden_layers=28),
        )
        self.assertEqual(resolve_model_num_hidden_layers(mcfg), 36)

        # TP=2, PP=2 with mixed [16G, 8G, 16G, 16G]: stage 0 bounded by 8G < stage 1 16G
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
            ]
        )
        import vllm.platforms.interface as iface_mod
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        with isolated_os_environ(clear_keys=("VLLM_PP_LAYER_PARTITION",)):
            iface_mod.set_assigned_physical_gpu_ids([0, 1, 2, 3])
            vllm_cfg = types.SimpleNamespace(
                model_config=types.SimpleNamespace(
                    dtype="torch.float16",
                    quantization=None,
                    hf_config=types.SimpleNamespace(num_hidden_layers=32),
                ),
                parallel_config=types.SimpleNamespace(
                    world_size=4,
                    tensor_parallel_size=2,
                    pipeline_parallel_size=2,
                ),
                cache_config=None,
                compilation_config=None,
                additional_config=None,
            )
            ArcA7X0Platform.check_and_update_config(vllm_cfg)
            parts = [int(x) for x in os.environ["VLLM_PP_LAYER_PARTITION"].split(",")]
            self.assertEqual(len(parts), 2)
            self.assertEqual(sum(parts), 32)
            self.assertLess(parts[0], parts[1])

    def test_serving_and_kernel_benchmarks_stage_c(self) -> None:
        bench_dir = ROOT_DIR / "benchmarks"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        import bench_a7x0_kernels
        import bench_a7x0_serving

        # Real 3-card mixed topology in auto mode uses len(devices)=3 and actual VRAMs
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
            ]
        )
        plan = bench_a7x0_serving.build_serving_plan(
            model="/tmp/my model",
            profile="auto",
            num_hidden_layers=32,
            input_len=4000,
            output_len=1000,
        )
        self.assertEqual(plan.profile, "mixed-pp2")
        self.assertEqual(plan.env.get("CCL_ZE_ENABLE"), "1")
        pp_idx = plan.command.index("--pipeline-parallel-size")
        self.assertEqual(plan.command[pp_idx + 1], "3")
        part = [int(x) for x in plan.env["VLLM_PP_LAYER_PARTITION"].split(",")]
        self.assertEqual((len(part), sum(part)), (3, 32))
        max_len_idx = plan.command.index("--max-model-len")
        self.assertEqual(plan.command[max_len_idx + 1], "5000")

        # Dry-run quotes paths with spaces safely via shlex.quote
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            rc = bench_a7x0_serving.main(
                ["--model", "/tmp/my model", "--profile", "single-a750", "--dry-run"]
            )
        self.assertEqual(rc, 0)
        self.assertIn("'/tmp/my model'", out_buf.getvalue())

        # Kernel benchmark validates positive --iters and negative --warmup
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                bench_a7x0_kernels.main(["--simulate", "--iters", "0"])
            with self.assertRaises(SystemExit):
                bench_a7x0_kernels.main(["--simulate", "--warmup", "-1"])


if __name__ == "__main__":
    unittest.main()
