"""Unit tests for Issue #11 (host-resident PLE) and Issue #12 (DG2 64 KiB Triton SLM)."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT_DIR / "python"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm, isolated_os_environ  # noqa: E402


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], dtype: Any, device: str = "cpu") -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type=device.split(":")[0], _raw=device)
        self.data = self

    def long(self) -> "_FakeTensor":
        return _FakeTensor(self.shape, "torch.int64", self.device._raw)

    def to(self, device: Any = None, dtype: Any = None, non_blocking: bool = False) -> "_FakeTensor":
        del non_blocking
        new_dev = (
            getattr(device, "_raw", str(device))
            if device is not None
            else self.device._raw
        )
        new_dtype = dtype if dtype is not None else self.dtype
        return _FakeTensor(self.shape, new_dtype, new_dev)

    def element_size(self) -> int:
        s = str(self.dtype).lower()
        if "32" in s:
            return 4
        if "8" in s:
            return 1
        return 2


class TestGemma4HostPLEAndTritonSLM(unittest.TestCase):
    def test_host_ple_policy_and_dtype_preservation(self) -> None:
        a750 = [
            FakeXPUProps(
                name="Intel(R) Arc(TM) A750 Graphics",
                total_memory=int(7.94 * 1024**3),
                max_compute_units=448,
            )
        ]
        install_mock_torch_and_vllm(a750)
        import torch
        from vllm_intel_a7x0.host_ple import (
            is_ple_prefix,
            resolve_host_ple_storage_dtype,
            should_use_host_ple,
        )

        self.assertTrue(is_ple_prefix("model.language_model.embed_tokens_per_layer"))
        self.assertTrue(is_ple_prefix("model.embed_tokens_per_layer"))
        self.assertTrue(is_ple_prefix("embed_tokens_per_layer"))
        self.assertFalse(is_ple_prefix("model.embed_tokens"))
        self.assertFalse(is_ple_prefix("lm_head"))

        gemma4_ple_bytes = 262144 * 10752 * 2  # 5.25 GiB
        a750_vram = int(7.94 * 1024**3)
        a770_16g_vram = 16 * (1024**3)

        with isolated_os_environ(clear_keys=("VLLM_A7X0_CPU_PLE", "VLLM_A7X0_CPU_PLE_DTYPE")):
            # Auto enables on 8 GiB A750 for 5.25 GiB PLE (66% of VRAM)
            self.assertTrue(
                should_use_host_ple(
                    "model.language_model.embed_tokens_per_layer",
                    gemma4_ple_bytes,
                    a750_vram,
                    is_dg2=True,
                )
            )
            # Auto leaves PLE on GPU on 16 GiB A770 (32.8% < 40%)
            self.assertFalse(
                should_use_host_ple(
                    "model.language_model.embed_tokens_per_layer",
                    gemma4_ple_bytes,
                    a770_16g_vram,
                    is_dg2=True,
                )
            )
            # Never auto-activates on non-DG2 GPUs
            self.assertFalse(
                should_use_host_ple(
                    "model.language_model.embed_tokens_per_layer",
                    gemma4_ple_bytes,
                    a750_vram,
                    is_dg2=False,
                )
            )
            # Official BF16 checkpoint preserves bfloat16 on host RAM under --dtype float16
            bf16_hf_cfg = types.SimpleNamespace(
                text_config=types.SimpleNamespace(torch_dtype="bfloat16")
            )
            self.assertEqual(
                resolve_host_ple_storage_dtype(torch.float16, hf_config=bf16_hf_cfg),
                torch.bfloat16,
            )
            fp16_hf_cfg = types.SimpleNamespace(dtype="float16")
            self.assertEqual(
                resolve_host_ple_storage_dtype(torch.float16, hf_config=fp16_hf_cfg),
                torch.float16,
            )

        with isolated_os_environ({"VLLM_A7X0_CPU_PLE": "1", "VLLM_A7X0_CPU_PLE_DTYPE": "fp16"}):
            self.assertTrue(
                should_use_host_ple(
                    "model.embed_tokens_per_layer",
                    1024,
                    a770_16g_vram,
                    is_dg2=False,
                )
            )
            self.assertEqual(
                resolve_host_ple_storage_dtype(torch.bfloat16),
                torch.float16,
            )

        with isolated_os_environ({"VLLM_A7X0_CPU_PLE": "0"}):
            self.assertFalse(
                should_use_host_ple(
                    "model.language_model.embed_tokens_per_layer",
                    gemma4_ple_bytes,
                    a750_vram,
                    is_dg2=True,
                )
            )

    def test_host_ple_method_and_vpe_hook_avoid_xpu_alloc(self) -> None:
        a750 = [
            FakeXPUProps(
                name="Intel(R) Arc(TM) A750 Graphics",
                total_memory=int(7.94 * 1024**3),
                max_compute_units=448,
            )
        ]
        install_mock_torch_and_vllm(a750)
        import torch
        import torch.nn.functional as F

        alloc_calls: list[tuple[tuple[int, ...], Any, Any]] = []
        embed_calls: list[tuple[str, str, Any]] = []

        orig_empty = getattr(torch, "empty", None)
        orig_embedding = getattr(F, "embedding", None)
        orig_get_default_dtype = getattr(torch, "get_default_dtype", None)

        def _fake_empty(*shape, dtype=None, device=None):
            alloc_calls.append((tuple(shape), dtype, device))
            return _FakeTensor(tuple(shape), dtype, device=str(device or "xpu:0"))

        def _fake_embedding(inp, weight):
            embed_calls.append((inp.device._raw, weight.device._raw, weight.dtype))
            return _FakeTensor((*inp.shape, weight.shape[1]), weight.dtype, device="cpu")

        # Install minimal mock vllm embedding + utils modules
        utils_mod = types.ModuleType("vllm.model_executor.utils")
        utils_mod.set_weight_attrs = lambda w, attrs: [
            setattr(w, k, v) for k, v in (attrs or {}).items()
        ]
        vpe_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")

        class _UnquantizedEmbeddingMethod:
            requires_device_loading = True
            supports_pre_processed_weights = True

            def create_weights(
                self,
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            ):
                del input_size, output_size, extra_weight_attrs
                w = torch.empty(
                    sum(output_partition_sizes),
                    input_size_per_partition,
                    dtype=params_dtype,
                    device="xpu:0",
                )
                layer.register_parameter("weight", w)

        class _QuantizedEmbeddingMethod:
            requires_device_loading = True

            def create_weights(self, layer, *_a, **_kw):
                layer.register_parameter("weight", _FakeTensor((4, 4), torch.int32, "xpu:0"))

        class _VocabParallelEmbedding:
            def __init__(
                self,
                num_embeddings,
                embedding_dim,
                params_dtype=None,
                org_num_embeddings=None,
                padding_size=64,
                quant_config=None,
                prefix="",
                *,
                disable_tp=False,
                reduce_results=True,
                quant_method=None,
                parallel_group=None,
            ):
                del org_num_embeddings, padding_size, disable_tp, reduce_results, parallel_group
                self.prefix = prefix
                self.params_dtype = params_dtype or torch.float16
                self.quant_method = (
                    quant_method
                    if quant_method is not None
                    else (
                        vpe_mod.resolve_quant_method(quant_config, self, prefix=prefix)
                        if quant_config is not None
                        else None
                    )
                    or _UnquantizedEmbeddingMethod()
                )
                self.quant_method.create_weights(
                    self,
                    embedding_dim,
                    [num_embeddings],
                    embedding_dim,
                    num_embeddings,
                    params_dtype=self.params_dtype,
                    weight_loader=lambda *a: None,
                )

            def register_parameter(self, name, param):
                setattr(self, name, param)

        class _ParallelLMHead(_VocabParallelEmbedding):
            pass

        vpe_mod.UnquantizedEmbeddingMethod = _UnquantizedEmbeddingMethod
        vpe_mod.VocabParallelEmbedding = _VocabParallelEmbedding
        vpe_mod.ParallelLMHead = _ParallelLMHead
        vpe_mod.pad_vocab_size = lambda n, p=64: ((n + p - 1) // p) * p
        vpe_mod.get_tensor_model_parallel_world_size = lambda: 1
        vpe_mod.resolve_quant_method = lambda qcfg, layer, prefix="": qcfg.get_quant_method(
            layer, prefix
        )

        saved_mods = {
            k: sys.modules.get(k)
            for k in (
                "vllm.model_executor.utils",
                "vllm.model_executor.layers.vocab_parallel_embedding",
            )
        }
        torch.empty = _fake_empty
        torch.get_default_dtype = lambda: torch.float16
        F.embedding = _fake_embedding
        sys.modules["vllm.model_executor.utils"] = utils_mod
        sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"] = vpe_mod
        try:
            from vllm_intel_a7x0.host_ple import install_host_ple_hook

            with isolated_os_environ({"VLLM_A7X0_CPU_PLE": "auto", "VLLM_A7X0_CPU_PLE_DTYPE": "bfloat16"}):
                self.assertTrue(install_host_ple_hook())
                self.assertTrue(install_host_ple_hook())  # idempotent

                # 1) Official Gemma 4 E4B unquantized PLE -> allocated on CPU in BF16, requires_device_loading=False
                unquant_qcfg = types.SimpleNamespace(get_quant_method=lambda layer, prefix: None)
                ple_layer = _VocabParallelEmbedding(
                    262144,
                    10752,
                    params_dtype=torch.float16,
                    quant_config=unquant_qcfg,
                    prefix="model.language_model.embed_tokens_per_layer",
                )
                self.assertFalse(ple_layer.quant_method.requires_device_loading)
                self.assertEqual(ple_layer.weight.device._raw, "cpu")
                self.assertEqual(ple_layer.weight.dtype, torch.bfloat16)
                self.assertEqual(alloc_calls[-1], ((262144, 10752), torch.bfloat16, "cpu"))
                # process_weights_after_loading is safe no-op
                self.assertIsNone(ple_layer.quant_method.process_weights_after_loading(ple_layer))

                # Forward lookup: XPU token IDs -> CPU BF16 gather -> FP16 output back on XPU
                xpu_ids = _FakeTensor((4,), torch.int64, device="xpu:0")
                out = ple_layer.quant_method.embedding(ple_layer, xpu_ids)
                self.assertEqual(embed_calls[-1], ("cpu", "cpu", torch.bfloat16))
                self.assertEqual(out.shape, (4, 10752))
                self.assertEqual(out.dtype, torch.float16)
                self.assertEqual(out.device._raw, "xpu:0")

                # 2) Quantized PLE (e.g. INT4 emb4 checkpoint) stays on its quantized method
                quant_qcfg = types.SimpleNamespace(
                    get_quant_method=lambda layer, prefix: _QuantizedEmbeddingMethod()
                )
                q_ple = _VocabParallelEmbedding(
                    262144,
                    10752,
                    params_dtype=torch.float16,
                    quant_config=quant_qcfg,
                    prefix="model.language_model.embed_tokens_per_layer",
                )
                self.assertIsInstance(q_ple.quant_method, _QuantizedEmbeddingMethod)

                # 3) Normal embed_tokens stays on XPU
                tok_layer = _VocabParallelEmbedding(
                    262144,
                    2560,
                    params_dtype=torch.float16,
                    prefix="model.embed_tokens",
                )
                self.assertEqual(tok_layer.weight.device._raw, "xpu:0")

                # 4) ParallelLMHead is never redirected
                lm_head = _ParallelLMHead(
                    262144,
                    10752,
                    params_dtype=torch.float16,
                    prefix="embed_tokens_per_layer",
                )
                self.assertEqual(lm_head.weight.device._raw, "xpu:0")
        finally:
            torch.empty = orig_empty
            torch.get_default_dtype = orig_get_default_dtype
            F.embedding = orig_embedding
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_dg2_triton_slm_budget_512_head_and_fail_fast(self) -> None:
        a750 = [
            FakeXPUProps(
                name="Intel(R) Arc(TM) A750 Graphics",
                total_memory=int(7.94 * 1024**3),
                max_compute_units=448,
            )
        ]
        install_mock_torch_and_vllm(a750)
        import torch
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from vllm_intel_a7x0.ops_routing import install_triton_dg2_slm_guard
        from vllm_intel_a7x0.platform import ArcA7X0Platform
        from vllm_intel_a7x0.triton_a7x0_config import (
            DG2_MAX_SLM_BYTES,
            estimate_triton_unified_attn_slm_bytes,
            get_dg2_triton_attn_config,
            validate_dg2_triton_attn_slm,
        )

        # Reproduce Issue #12 exact upstream math: 81,920 B > 65,536 B
        upstream_slm = estimate_triton_unified_attn_slm_bytes(
            head_size_padded=512, tile_size=32, element_size=2, block_m=16, num_stages=1
        )
        self.assertEqual(upstream_slm, 81920)
        self.assertGreater(upstream_slm, DG2_MAX_SLM_BYTES)

        # DG2 tuned 512-head FP16 config fits comfortably at 49,152 B <= 65,536 B
        for max_q, is_3d in ((64, False), (1, False), (1, True)):
            cfg = get_dg2_triton_attn_config(
                head_size_padded=512, max_seqlen_q=max_q, is_3d=is_3d, element_size=2
            )
            self.assertEqual((cfg.tile_size, cfg.num_warps, cfg.num_stages), (16, 2, 1))

        fits_512_fp16, req_512_fp16, _ = validate_dg2_triton_attn_slm(512, element_size=2)
        self.assertTrue(fits_512_fp16)
        self.assertEqual(req_512_fp16, 49152)

        fits_256_fp16, req_256_fp16, _ = validate_dg2_triton_attn_slm(256, element_size=2)
        self.assertTrue(fits_256_fp16)
        self.assertEqual(req_256_fp16, 24576)

        fits_512_fp32, req_512_fp32, _ = validate_dg2_triton_attn_slm(512, element_size=4)
        self.assertFalse(fits_512_fp32)
        self.assertEqual(req_512_fp32, 98304)

        # Pre-request backend validation: Gemma 4 FP16 head=512 passes, FP32 head=512 fails fast
        ok_selector = types.SimpleNamespace(
            head_size=512,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            use_sparse=False,
            use_mla=False,
        )
        self.assertEqual(
            ArcA7X0Platform.get_attn_backend_cls(AttentionBackendEnum.TRITON_ATTN, ok_selector),
            AttentionBackendEnum.TRITON_ATTN.get_path(),
        )
        bad_selector = types.SimpleNamespace(
            head_size=512,
            dtype=torch.float32,
            kv_cache_dtype="auto",
            use_sparse=False,
            use_mla=False,
        )
        with self.assertRaises(ValueError) as ctx:
            ArcA7X0Platform.get_attn_backend_cls(AttentionBackendEnum.TRITON_ATTN, bad_selector)
        self.assertIn("65536", str(ctx.exception))

        # Runtime SLM guard on stock/unpatched vllm.v1.attention.ops.triton_unified_attention
        import vllm.platforms as platforms_pkg

        saved_platform = platforms_pkg.current_platform
        platforms_pkg.current_platform = ArcA7X0Platform()
        ops_pkg_name = "vllm.v1.attention.ops"
        tua_name = "vllm.v1.attention.ops.triton_unified_attention"
        saved_ops_pkg = sys.modules.get(ops_pkg_name)
        saved_tua = sys.modules.get(tua_name)
        launched: list[dict[str, Any]] = []

        class _FakeKernel:
            def __getitem__(self, grid):
                def _run(*args, **kwargs):
                    del args
                    launched.append({"grid": grid, **kwargs})

                return _run

        fake_ops_pkg = types.ModuleType(ops_pkg_name)
        fake_tua = types.ModuleType(tua_name)
        fake_tua._get_tile_size = lambda hs, sw, es, is_prefill: 32 if is_prefill else 16
        fake_tua.kernel_unified_attention = _FakeKernel()
        fake_ops_pkg.triton_unified_attention = fake_tua
        sys.modules[ops_pkg_name] = fake_ops_pkg
        sys.modules[tua_name] = fake_tua
        try:
            self.assertTrue(install_triton_dg2_slm_guard())
            # Unpatched prefill tile 32 for head_size=512 is clamped to 16 on DG2
            self.assertEqual(fake_tua._get_tile_size(512, 0, 2, True), 16)
            self.assertEqual(fake_tua._get_tile_size(256, 512, 2, True), 16)
            self.assertEqual(fake_tua._get_tile_size(64, 0, 2, True), 32)

            # 2D prefill kernel proxy clamps TILE_SIZE=32 -> 16 and injects num_warps=2, num_stages=1
            fake_tua.kernel_unified_attention[(8, 4)](
                query_ptr=_FakeTensor((16, 4, 512), torch.float16, "xpu:0"),
                HEAD_SIZE_PADDED=512,
                TILE_SIZE=32,
                BLOCK_M=16,
                IS_3D=False,
                KV_QUANT_MODE="NONE",
            )
            self.assertEqual(launched[-1]["TILE_SIZE"], 16)
            self.assertEqual(launched[-1]["num_warps"], 2)
            self.assertEqual(launched[-1]["num_stages"], 1)

            # 3D decode kernel proxy also clamps oversized TILE_SIZE=32 -> 16
            fake_tua.kernel_unified_attention[(8, 4, 16)](
                query_ptr=_FakeTensor((1, 4, 512), torch.float16, "xpu:0"),
                HEAD_SIZE_PADDED=512,
                TILE_SIZE=32,
                BLOCK_M=16,
                IS_3D=True,
                KV_QUANT_MODE="NONE",
            )
            self.assertEqual(launched[-1]["TILE_SIZE"], 16)
            self.assertEqual(launched[-1]["num_warps"], 2)
            self.assertEqual(launched[-1]["num_stages"], 1)

            # Impossible FP32 512-head launch fails fast before invoking Triton kernel
            with self.assertRaises(ValueError):
                fake_tua.kernel_unified_attention[(8, 4)](
                    query_ptr=_FakeTensor((16, 4, 512), torch.float32, "xpu:0"),
                    HEAD_SIZE_PADDED=512,
                    TILE_SIZE=16,
                    BLOCK_M=16,
                    IS_3D=False,
                    KV_QUANT_MODE="NONE",
                )
        finally:
            platforms_pkg.current_platform = saved_platform
            if saved_tua is None:
                sys.modules.pop(tua_name, None)
            else:
                sys.modules[tua_name] = saved_tua
            if saved_ops_pkg is None:
                sys.modules.pop(ops_pkg_name, None)
            else:
                sys.modules[ops_pkg_name] = saved_ops_pkg


if __name__ == "__main__":
    unittest.main()
