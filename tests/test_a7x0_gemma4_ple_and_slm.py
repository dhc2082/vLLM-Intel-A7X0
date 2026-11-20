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
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        device: str = "cpu",
        values: list[int] | None = None,
        slice_offset: int = 0,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type=device.split(":")[0], _raw=device)
        self.data = self
        self._values = list(values) if values is not None else None
        self.slice_offset = slice_offset

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __getitem__(self, key: Any) -> "_FakeTensor":
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            assert step == 1
            new_shape = (max(0, stop - start),) + self.shape[1:]
            new_vals = self._values[start:stop] if self._values is not None else None
            return _FakeTensor(
                new_shape,
                self.dtype,
                self.device._raw,
                values=new_vals,
                slice_offset=self.slice_offset + start,
            )
        raise TypeError(f"Unsupported index {key!r}")

    def __sub__(self, other: int) -> "_FakeTensor":
        new_vals = (
            [v - int(other) for v in self._values]
            if self._values is not None
            else None
        )
        return _FakeTensor(
            self.shape, self.dtype, self.device._raw, values=new_vals
        )

    def tolist(self) -> list[int]:
        if self._values is None:
            return [0] * (self.shape[0] if self.shape else 0)
        return list(self._values)

    def long(self) -> "_FakeTensor":
        return _FakeTensor(self.shape, "torch.int64", self.device._raw, self._values)

    def to(self, device: Any = None, dtype: Any = None, non_blocking: bool = False) -> "_FakeTensor":
        del non_blocking
        new_dev = (
            getattr(device, "_raw", str(device))
            if device is not None
            else self.device._raw
        )
        new_dtype = dtype if dtype is not None else self.dtype
        return _FakeTensor(self.shape, new_dtype, new_dev, self._values, self.slice_offset)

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

    def test_dg2_long_prefill_query_subchunking_and_sync_issue13(self) -> None:
        a750 = [
            FakeXPUProps(
                name="Intel(R) Arc(TM) A750 Graphics",
                total_memory=int(7.94 * 1024**3),
                max_compute_units=448,
            )
        ]
        install_mock_torch_and_vllm(a750)
        import torch
        from vllm_intel_a7x0.ops_routing import install_triton_dg2_slm_guard
        from vllm_intel_a7x0.platform import ArcA7X0Platform
        from vllm_intel_a7x0.triton_a7x0_config import (
            get_dg2_prefill_query_chunk_size,
            maybe_run_dg2_chunked_unified_attention,
        )

        # 1) Chunk sizing policy across Gemma 4 local vs global layers & decode
        with isolated_os_environ(
            clear_keys=(
                "VLLM_A7X0_TRITON_PREFILL_CHUNK_Q",
                "VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET",
                "VLLM_A7X0_PREFILL_SYNC_PER_CHUNK",
            )
        ):
            # Sliding-window local layers (head=256, window=512, chunk=1024) stay unsplit
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(
                    256, max_seqlen_q=1024, max_seqlen_k=32256, sliding_window=512, block_q=4
                ),
                1024,
            )
            # Short global prompts stay unsplit
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(
                    512, max_seqlen_q=128, max_seqlen_k=128, sliding_window=0, block_q=4
                ),
                128,
            )
            # Decode never splits
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(
                    512, max_seqlen_q=1, max_seqlen_k=32256, sliding_window=0, block_q=4
                ),
                1,
            )
            # Gemma 4 global 512-head at 32k with chunk=1024 -> 32-token safe waves
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(
                    512, max_seqlen_q=1024, max_seqlen_k=32256, sliding_window=0, block_q=4
                ),
                32,
            )
            # Gemma 4 global 512-head at 4k -> 64-token waves
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(
                    512, max_seqlen_q=1024, max_seqlen_k=4096, sliding_window=0, block_q=4
                ),
                64,
            )

        with isolated_os_environ({"VLLM_A7X0_TRITON_PREFILL_CHUNK_Q": "0"}):
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(512, 1024, 32256, 0, block_q=4), 1024
            )
        with isolated_os_environ({"VLLM_A7X0_TRITON_PREFILL_CHUNK_Q": "128"}):
            self.assertEqual(
                get_dg2_prefill_query_chunk_size(512, 1024, 32256, 0, block_q=4), 128
            )

        # 2) Exact single-seq & multi-seq sub-chunking + XPU queue drain + stock wrapper
        orig_tensor = getattr(torch, "tensor", None)
        orig_sync = getattr(torch.xpu, "synchronize", None)
        sync_calls = 0

        def _fake_tensor(data: list[int], dtype: Any = None, device: Any = "cpu") -> _FakeTensor:
            dev_str = getattr(device, "_raw", str(device))
            return _FakeTensor((len(data),), dtype or torch.int32, dev_str, values=list(data))

        def _fake_sync() -> None:
            nonlocal sync_calls
            sync_calls += 1

        torch.tensor = _fake_tensor
        torch.xpu.synchronize = _fake_sync
        import vllm.platforms as platforms_pkg

        saved_platform = platforms_pkg.current_platform
        platforms_pkg.current_platform = ArcA7X0Platform()
        ops_pkg_name = "vllm.v1.attention.ops"
        tua_name = "vllm.v1.attention.ops.triton_unified_attention"
        ta_name = "vllm.v1.attention.backends.triton_attn"
        saved_ops_pkg = sys.modules.get(ops_pkg_name)
        saved_tua = sys.modules.get(tua_name)
        saved_ta_ua = getattr(sys.modules.get(ta_name), "unified_attention", None)
        try:
            with isolated_os_environ(
                clear_keys=(
                    "VLLM_A7X0_TRITON_PREFILL_CHUNK_Q",
                    "VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET",
                    "VLLM_A7X0_PREFILL_SYNC_PER_CHUNK",
                )
            ):
                # Single-sequence Issue #13 shape: chunk=1024 at 32,256 total KV tokens
                calls: list[dict[str, Any]] = []

                def _record_attn(**kwargs: Any) -> None:
                    calls.append(kwargs)

                q = _FakeTensor((1024, 8, 512), torch.float16, "xpu:0")
                k = _FakeTensor((2048, 16, 2, 512), torch.float16, "xpu:0")
                v = _FakeTensor((2048, 16, 2, 512), torch.float16, "xpu:0")
                out = _FakeTensor((1024, 8, 512), torch.float16, "xpu:0")
                cu_q = _FakeTensor((2,), torch.int32, "xpu:0", values=[0, 1024])
                seq_k = _FakeTensor((1,), torch.int32, "xpu:0", values=[32256])
                bt = _FakeTensor((1, 2048), torch.int32, "xpu:0")

                handled = maybe_run_dg2_chunked_unified_attention(
                    _record_attn,
                    q=q,
                    k=k,
                    v=v,
                    out=out,
                    cu_seqlens_q=cu_q,
                    max_seqlen_q=1024,
                    seqused_k=seq_k,
                    max_seqlen_k=32256,
                    window_size=(-1, -1),
                    block_table=bt,
                    causal=True,
                    q_descale=None,
                    k_descale=None,
                    v_descale=None,
                    extra_kwargs={"softmax_scale": 0.044, "seq_threshold_3D": 128},
                )
                self.assertTrue(handled)
                self.assertEqual(len(calls), 32)
                self.assertEqual(sync_calls, 32)
                # First sub-chunk attends context 31232..31263 (seqused_k=31264, len=32)
                self.assertEqual(calls[0]["q"].slice_offset, 0)
                self.assertEqual(calls[0]["q"].shape[0], 32)
                self.assertEqual(calls[0]["out"].slice_offset, 0)
                self.assertEqual(calls[0]["seqused_k"].tolist(), [31264])
                self.assertEqual(calls[0]["cu_seqlens_q"].tolist(), [0, 32])
                self.assertIsNone(calls[0]["seq_threshold_3D"])
                # Last sub-chunk attends up to 32256
                self.assertEqual(calls[-1]["q"].slice_offset, 992)
                self.assertEqual(calls[-1]["out"].slice_offset, 992)
                self.assertEqual(calls[-1]["seqused_k"].tolist(), [32256])

                # Multi-sequence mixed batch: seq0 prefill(1024, k=16384) + seq1 decode(1, k=2048)
                multi_calls: list[dict[str, Any]] = []
                q_m = _FakeTensor((1025, 8, 512), torch.float16, "xpu:0")
                out_m = _FakeTensor((1025, 8, 512), torch.float16, "xpu:0")
                cu_m = _FakeTensor((3,), torch.int32, "xpu:0", values=[0, 1024, 1025])
                sk_m = _FakeTensor((2,), torch.int32, "xpu:0", values=[16384, 2048])
                bt_m = _FakeTensor((2, 1024), torch.int32, "xpu:0")
                kd_m = _FakeTensor((2, 2), torch.float32, "xpu:0")
                sync_calls = 0
                handled_m = maybe_run_dg2_chunked_unified_attention(
                    lambda **kw: multi_calls.append(kw),
                    q=q_m,
                    k=k,
                    v=v,
                    out=out_m,
                    cu_seqlens_q=cu_m,
                    max_seqlen_q=1024,
                    seqused_k=sk_m,
                    max_seqlen_k=16384,
                    window_size=(-1, -1),
                    block_table=bt_m,
                    causal=True,
                    q_descale=None,
                    k_descale=kd_m,
                    v_descale=kd_m,
                )
                self.assertTrue(handled_m)
                # 32 chunks for seq0 + 1 unsplit decode for seq1
                self.assertEqual(len(multi_calls), 33)
                self.assertEqual(multi_calls[0]["block_table"].slice_offset, 0)
                self.assertEqual(multi_calls[0]["k_descale"].slice_offset, 0)
                self.assertEqual(multi_calls[-1]["q"].slice_offset, 1024)
                self.assertEqual(multi_calls[-1]["q"].shape[0], 1)
                self.assertEqual(multi_calls[-1]["seqused_k"].tolist(), [2048])
                self.assertEqual(multi_calls[-1]["block_table"].slice_offset, 1)
                self.assertEqual(multi_calls[-1]["k_descale"].slice_offset, 1)

                # Stock/unpatched unified_attention wrapper also rebinds triton_attn.unified_attention
                stock_calls: list[dict[str, Any]] = []

                def _fake_stock_unified_attention(
                    q,
                    k,
                    v,
                    out,
                    cu_seqlens_q,
                    max_seqlen_q,
                    seqused_k,
                    max_seqlen_k,
                    softmax_scale,
                    causal,
                    window_size,
                    block_table,
                    softcap=0,
                    q_descale=None,
                    k_descale=None,
                    v_descale=None,
                    seq_threshold_3D=None,
                    qq_bias=None,
                    mm_prefix_range=None,
                    rswa_prefix_lens=None,
                    rswa_window=None,
                    chunk_lookback=-1,
                ):
                    stock_calls.append(
                        {"max_seqlen_q": max_seqlen_q, "seqused_k": seqused_k.tolist()}
                    )

                fake_ops_pkg = types.ModuleType(ops_pkg_name)
                fake_tua = types.ModuleType(tua_name)
                fake_tua.unified_attention = _fake_stock_unified_attention
                fake_ops_pkg.triton_unified_attention = fake_tua
                sys.modules[ops_pkg_name] = fake_ops_pkg
                sys.modules[tua_name] = fake_tua
                ta_mod = sys.modules[ta_name]
                ta_mod.unified_attention = _fake_stock_unified_attention

                self.assertTrue(install_triton_dg2_slm_guard())
                self.assertIs(ta_mod.unified_attention, fake_tua.unified_attention)
                ta_mod.unified_attention(
                    q=q,
                    k=k,
                    v=v,
                    out=out,
                    cu_seqlens_q=cu_q,
                    max_seqlen_q=1024,
                    seqused_k=seq_k,
                    max_seqlen_k=32256,
                    softmax_scale=0.044,
                    causal=True,
                    window_size=(-1, -1),
                    block_table=bt,
                )
                self.assertEqual(len(stock_calls), 32)
                self.assertEqual(stock_calls[0]["max_seqlen_q"], 32)
                self.assertEqual(stock_calls[-1]["seqused_k"], [32256])
        finally:
            if orig_tensor is None:
                delattr(torch, "tensor")
            else:
                torch.tensor = orig_tensor
            if orig_sync is None:
                if hasattr(torch.xpu, "synchronize"):
                    delattr(torch.xpu, "synchronize")
            else:
                torch.xpu.synchronize = orig_sync
            platforms_pkg.current_platform = saved_platform
            if saved_tua is None:
                sys.modules.pop(tua_name, None)
            else:
                sys.modules[tua_name] = saved_tua
            if saved_ops_pkg is None:
                sys.modules.pop(ops_pkg_name, None)
            else:
                sys.modules[ops_pkg_name] = saved_ops_pkg
            if ta_name in sys.modules:
                if saved_ta_ua is None and hasattr(sys.modules[ta_name], "unified_attention"):
                    delattr(sys.modules[ta_name], "unified_attention")
                elif saved_ta_ua is not None:
                    sys.modules[ta_name].unified_attention = saved_ta_ua

    def test_i915_engine_timeout_probe_and_scheduler_guards_issue13(self) -> None:
        import os
        import tempfile

        a750 = [
            FakeXPUProps(
                name="Intel(R) Arc(TM) A750 Graphics",
                total_memory=int(7.94 * 1024**3),
                max_compute_units=448,
            )
        ]
        install_mock_torch_and_vllm(a750)
        from vllm_intel_a7x0.multi_gpu import (
            PCIeDeviceHealth,
            PCIeReBARReport,
            probe_pcie_rebar_and_driver,
        )
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        with tempfile.TemporaryDirectory() as tmpdir:
            sys_root = Path(tmpdir)
            dev_dir = sys_root / "bus" / "pci" / "devices" / "0000:03:00.0"
            dev_dir.mkdir(parents=True)
            (dev_dir / "vendor").write_text("0x8086\n", encoding="utf-8")
            (dev_dir / "device").write_text("0x56a1\n", encoding="utf-8")
            (dev_dir / "resource").write_text(
                "0x0000000000000000 0x0000000000ffffff 0x0000000000040200\n"
                "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
                "0x0000004000000000 0x00000041ffffffff 0x000000000014220c\n",
                encoding="utf-8",
            )
            drv_target = sys_root / "bus" / "pci" / "drivers" / "i915"
            drv_target.mkdir(parents=True)
            os.symlink(str(drv_target), str(dev_dir / "driver"))
            ccs0 = dev_dir / "drm" / "card0" / "engine" / "ccs0"
            ccs0.mkdir(parents=True)
            (ccs0 / "preempt_timeout_ms").write_text("640\n", encoding="utf-8")
            (ccs0 / "heartbeat_interval_ms").write_text("2500\n", encoding="utf-8")

            report = probe_pcie_rebar_and_driver(sysfs_root=str(sys_root))
            self.assertEqual(len(report.devices), 1)
            self.assertEqual(report.devices[0].preempt_timeout_ms, 640)
            self.assertEqual(report.devices[0].heartbeat_interval_ms, 2500)
            self.assertTrue(
                any("Fence expiration time out" in w for w in report.warnings)
            )

            # Issue #13 launch config on i915: disables async_scheduling and caps 1024 -> 512
            with isolated_os_environ(
                clear_keys=(
                    "VLLM_A7X0_I915_ALLOW_ASYNC_SCHED",
                    "VLLM_A7X0_I915_MAX_BATCHED_TOKENS",
                )
            ):
                cfg = types.SimpleNamespace(
                    model_config=types.SimpleNamespace(max_model_len=32768),
                    scheduler_config=types.SimpleNamespace(
                        max_model_len=32768,
                        max_num_batched_tokens=1024,
                        max_num_encoder_input_tokens=1024,
                        encoder_cache_size=1024,
                        max_num_seqs=10,
                        enable_chunked_prefill=True,
                        is_multimodal_model=False,
                        async_scheduling=True,
                    ),
                )
                ArcA7X0Platform._apply_i915_long_prefill_guards(cfg, report)
                self.assertFalse(cfg.scheduler_config.async_scheduling)
                self.assertEqual(cfg.scheduler_config.max_num_batched_tokens, 512)
                self.assertEqual(cfg.scheduler_config.max_num_encoder_input_tokens, 512)
                self.assertEqual(cfg.scheduler_config.encoder_cache_size, 512)

                # Multimodal model keeps max_num_batched_tokens untouched
                cfg_mm = types.SimpleNamespace(
                    model_config=types.SimpleNamespace(max_model_len=32768),
                    scheduler_config=types.SimpleNamespace(
                        max_model_len=32768,
                        max_num_batched_tokens=1024,
                        max_num_seqs=10,
                        enable_chunked_prefill=True,
                        is_multimodal_model=True,
                        async_scheduling=True,
                    ),
                )
                ArcA7X0Platform._apply_i915_long_prefill_guards(cfg_mm, report)
                self.assertFalse(cfg_mm.scheduler_config.async_scheduling)
                self.assertEqual(cfg_mm.scheduler_config.max_num_batched_tokens, 1024)

            # Explicit env opt-outs preserve user values
            with isolated_os_environ(
                {
                    "VLLM_A7X0_I915_ALLOW_ASYNC_SCHED": "1",
                    "VLLM_A7X0_I915_MAX_BATCHED_TOKENS": "0",
                }
            ):
                cfg_opt = types.SimpleNamespace(
                    model_config=types.SimpleNamespace(max_model_len=32768),
                    scheduler_config=types.SimpleNamespace(
                        max_model_len=32768,
                        max_num_batched_tokens=1024,
                        max_num_seqs=10,
                        enable_chunked_prefill=True,
                        is_multimodal_model=False,
                        async_scheduling=True,
                    ),
                )
                ArcA7X0Platform._apply_i915_long_prefill_guards(cfg_opt, report)
                self.assertTrue(cfg_opt.scheduler_config.async_scheduling)
                self.assertEqual(cfg_opt.scheduler_config.max_num_batched_tokens, 1024)

            # Intel 'xe' KMD leaves async_scheduling and max_num_batched_tokens untouched
            xe_report = PCIeReBARReport(
                devices=[
                    PCIeDeviceHealth(
                        pci_bdf="0000:03:00.0",
                        device_id="0x56a1",
                        sku_hint="Arc A750",
                        kernel_driver="xe",
                        lmem_bar_bytes=8 * (1024**3),
                        rebar_enabled=True,
                    )
                ],
                all_rebar_enabled=True,
                drivers=("xe",),
                warnings=[],
            )
            with isolated_os_environ(
                clear_keys=(
                    "VLLM_A7X0_I915_ALLOW_ASYNC_SCHED",
                    "VLLM_A7X0_I915_MAX_BATCHED_TOKENS",
                )
            ):
                cfg_xe = types.SimpleNamespace(
                    model_config=types.SimpleNamespace(max_model_len=32768),
                    scheduler_config=types.SimpleNamespace(
                        max_model_len=32768,
                        max_num_batched_tokens=1024,
                        max_num_seqs=10,
                        enable_chunked_prefill=True,
                        is_multimodal_model=False,
                        async_scheduling=True,
                    ),
                )
                ArcA7X0Platform._apply_i915_long_prefill_guards(cfg_xe, xe_report)
                self.assertTrue(cfg_xe.scheduler_config.async_scheduling)
                self.assertEqual(cfg_xe.scheduler_config.max_num_batched_tokens, 1024)


if __name__ == "__main__":
    unittest.main()
