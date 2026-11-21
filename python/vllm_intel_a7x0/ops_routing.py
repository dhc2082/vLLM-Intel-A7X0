"""Out-of-tree custom op & layer routing for Intel Arc A7X0 (DG2 / Xe-HPG)."""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ROUTING_REGISTERED = False


def _is_fake_or_compiling(*tensors: Any) -> bool:
    compiler_mod = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler_mod, "is_compiling", None)
    if callable(is_compiling):
        try:
            if is_compiling():
                return True
        except Exception:
            pass
    for t in tensors:
        if t is None:
            continue
        cls_t = type(t)
        if cls_t.__name__ == "FakeTensor" or "fake_tensor" in getattr(
            cls_t, "__module__", ""
        ):
            return True
    return False


def _is_16b_aligned(*tensors: Any) -> bool:
    for t in tensors:
        if t is None or _is_fake_or_compiling(t):
            continue
        data_ptr_fn = getattr(t, "data_ptr", None)
        if not callable(data_ptr_fn):
            continue
        try:
            if int(data_ptr_fn()) % 16 != 0:
                return False
        except Exception:
            continue
    return True


def _same_device(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return True
    return getattr(a, "device", None) == getattr(b, "device", None)


def _tensor_ndim(t: Any) -> int:
    dim_fn = getattr(t, "dim", None)
    if callable(dim_fn):
        return int(dim_fn())
    return int(getattr(t, "ndim", 0))


def _is_weight_esimd_compatible(
    weight: Any, hidden_size: int, ref_tensor: Any
) -> bool:
    if weight is None:
        return True
    if not hasattr(weight, "shape"):
        # Unit-test lightweight Python list mock
        return isinstance(weight, (list, tuple)) and len(weight) == hidden_size
    if _tensor_ndim(weight) != 1 or int(weight.shape[0]) != hidden_size:
        return False
    if getattr(weight, "dtype", None) != torch.float16:
        return False
    is_contig_fn = getattr(weight, "is_contiguous", None)
    if callable(is_contig_fn) and not is_contig_fn():
        return False
    if not _same_device(ref_tensor, weight):
        return False
    return _is_16b_aligned(weight)


def has_native_a7x0_kernels() -> bool:
    """Return True if the compiled _a7x0_C SYCL/ESIMD extension is loaded."""
    return hasattr(torch.ops, "_a7x0_C") and any(
        hasattr(torch.ops._a7x0_C, op_name)
        for op_name in (
            "esimd_gemv_w4a16",
            "esimd_gemv_fp16",
            "esimd_fused_add_rmsnorm",
            "paged_attn_decode",
            "esimd_silu_and_mul",
            "esimd_rotary_embedding",
        )
    )


def select_rmsnorm_backend(
    num_tokens: int,
    hidden_size: int,
    *,
    is_fp16: bool = True,
    is_contiguous: bool = True,
    has_variance_override: bool = False,
) -> str:
    """Choose RMSNorm / FusedAddRMSNorm backend on Arc A7X0.

    Decode calls with small token counts (`1 <= num_tokens <= 8`) on contiguous
    FP16 tensors (`hidden_size >= 16` and `hidden_size % 8 == 0`) avoid PyTorch/Triton
    launch overhead by routing to `_a7x0_C.esimd_fused_add_rmsnorm` / `_a7x0_C.esimd_rmsnorm`.
    """
    use_esimd = os.environ.get("VLLM_A7X0_ESIMD_RMSNORM", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if (
        use_esimd
        and is_fp16
        and is_contiguous
        and not has_variance_override
        and 1 <= num_tokens <= 8
        and hidden_size >= 16
        and hidden_size % 8 == 0
        and hasattr(torch.ops, "_a7x0_C")
        and hasattr(torch.ops._a7x0_C, "esimd_fused_add_rmsnorm")
        and hasattr(torch.ops._a7x0_C, "esimd_rmsnorm")
    ):
        return "a7x0_esimd_rmsnorm"
    return "native_rmsnorm"


def _esimd_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.ops._a7x0_C.esimd_fused_add_rmsnorm(x, residual, weight, float(eps))
    return x, residual


def _esimd_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    return torch.ops._a7x0_C.esimd_rmsnorm(x, weight, torch.empty_like(x), float(eps))


def a7x0_fused_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused `residual += hidden_states; rmsnorm(residual)` on A7X0."""
    hidden_size = int(hidden_states.shape[-1])
    num_tokens = int(hidden_states.numel()) // hidden_size if hidden_size > 0 else 0
    is_fp16 = (
        hidden_states.dtype == torch.float16 and residual.dtype == torch.float16
    )
    is_contig = (
        hidden_states.is_contiguous()
        and residual.is_contiguous()
        and _same_device(hidden_states, residual)
        and _is_16b_aligned(hidden_states, residual)
        and _is_weight_esimd_compatible(weight, hidden_size, hidden_states)
    )

    if (
        select_rmsnorm_backend(
            num_tokens,
            hidden_size,
            is_fp16=is_fp16,
            is_contiguous=is_contig,
        )
        == "a7x0_esimd_rmsnorm"
    ):
        return _esimd_fused_add_rms_norm(hidden_states, residual, weight, eps)

    # Pure PyTorch FP32 fallback (matches vLLM native accumulation semantics)
    residual_out = residual + hidden_states
    residual.copy_(residual_out)
    x_fp32 = residual.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = (x_fp32 * inv_rms).to(hidden_states.dtype)
    if weight is not None:
        normed = normed * weight
    return normed, residual


def a7x0_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Execute standalone RMSNorm on A7X0."""
    hidden_size = int(x.shape[-1])
    num_tokens = int(x.numel()) // hidden_size if hidden_size > 0 else 0
    is_contig = (
        x.is_contiguous()
        and _is_16b_aligned(x)
        and _is_weight_esimd_compatible(weight, hidden_size, x)
    )
    if (
        select_rmsnorm_backend(
            num_tokens,
            hidden_size,
            is_fp16=(x.dtype == torch.float16),
            is_contiguous=is_contig,
        )
        == "a7x0_esimd_rmsnorm"
    ):
        return _esimd_rms_norm(x, weight, eps)

    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = (x_fp32 * inv_rms).to(x.dtype)
    if weight is not None:
        normed = normed * weight
    return normed


def select_w4a16_kernel_backend(
    m: int,
    k: int,
    n: int,
    *,
    group_size: int = 128,
    has_zero_points: bool = True,
) -> str:
    """Choose optimal W4A16 linear backend for Arc A7X0.

    - Small-batch decode (1 <= M <= 4, K % 128 == 0): prefer native ESIMD W4A16
      GEMV when compiled (`_a7x0_C.esimd_gemv_w4a16`). Both symmetric and
      asymmetric (repacked K-nibbles) zero points are supported.
    - Prefill / general shapes: use oneDNN `int4_gemm_w4a16` (native DG2 XMX).
    """
    use_esimd = os.environ.get("VLLM_A7X0_ENABLE_ESIMD_GEMV", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if (
        use_esimd
        and hasattr(torch.ops, "_a7x0_C")
        and hasattr(torch.ops._a7x0_C, "esimd_gemv_w4a16")
        and 1 <= m <= 4
        and group_size == 128
        and k % 128 == 0
    ):
        return "a7x0_esimd_w4a16"
    return "onednn_w4a16"


def register_gdn_triton_override() -> bool:
    """Register OOT QwenGatedDeltaNetAttention override for DG2 stability."""
    try:
        from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
    except Exception as exc:  # pragma: no cover - defensive import guard
        logger.debug("Skipping QwenGatedDeltaNetAttention OOT registration: %s", exc)
        return False

    reg_name = "QwenGatedDeltaNetAttention"
    if reg_name in op_registry_oot:
        return True

    @PluggableLayer.register_oot(name=reg_name)
    class QwenGatedDeltaNetAttentionA7X0(QwenGatedDeltaNetAttention):
        """Force FLA Triton path on Arc A7X0 to avoid DG2 IGC DPAS crashes."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if getattr(self, "gdn_xpu_backend", None) is not None:
                self.gdn_xpu_backend = "triton"
            if os.environ.get("VLLM_A7X0_GDN_MODE", "xpu_triton").lower() == "cuda":
                self._forward_method = self.forward_cuda

    logger.info_once(
        "Arc A7X0: registered QwenGatedDeltaNetAttentionA7X0 (FLA Triton path)."
    )
    return True


def install_runtime_dispatch_fallbacks() -> None:
    """Install lightweight runtime fallbacks when running on unpatched vLLM."""
    try:
        import vllm.model_executor.layers.utils as layer_utils
        from .linear_dispatch import a7x0_unquantized_gemm

        if not getattr(layer_utils.dispatch_unquantized_gemm, "_is_a7x0_wrapped", False):
            orig_dispatch = layer_utils.dispatch_unquantized_gemm

            def _a7x0_dispatch_unquantized_gemm(linear_backend: str = "auto"):
                from vllm.platforms import current_platform

                if current_platform.is_xpu() and getattr(
                    current_platform, "is_xe_hpg", lambda: False
                )():
                    return a7x0_unquantized_gemm
                return orig_dispatch(linear_backend)

            _a7x0_dispatch_unquantized_gemm._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            layer_utils.dispatch_unquantized_gemm = _a7x0_dispatch_unquantized_gemm
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime unquantized linear hook: %s", exc)

    try:
        from vllm.model_executor.kernels.linear.mixed_precision.xpu import (
            XPUwNa16LinearKernel,
        )
        from .linear_dispatch import a7x0_wna16_apply, prepare_w4a16_esimd_cache

        if hasattr(XPUwNa16LinearKernel, "process_weights_after_loading") and not getattr(
            XPUwNa16LinearKernel.process_weights_after_loading, "_is_a7x0_wrapped", False
        ):
            orig_process = XPUwNa16LinearKernel.process_weights_after_loading

            def _a7x0_process_weights_after_loading(self, layer):
                orig_process(self, layer)
                from vllm.platforms import current_platform

                if getattr(current_platform, "is_xe_hpg", lambda: False)():
                    prepare_w4a16_esimd_cache(self, layer)

            _a7x0_process_weights_after_loading._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            XPUwNa16LinearKernel.process_weights_after_loading = _a7x0_process_weights_after_loading  # type: ignore[method-assign]

        if not getattr(XPUwNa16LinearKernel.apply_weights, "_is_a7x0_wrapped", False):
            orig_apply = XPUwNa16LinearKernel.apply_weights

            def _a7x0_apply_weights(self, layer, x, bias=None):
                from vllm.platforms import current_platform

                if getattr(current_platform, "is_xe_hpg", lambda: False)():
                    return a7x0_wna16_apply(self, layer, x, bias)
                return orig_apply(self, layer, x, bias)

            _a7x0_apply_weights._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            XPUwNa16LinearKernel.apply_weights = _a7x0_apply_weights  # type: ignore[method-assign]
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime WNA16 linear hook: %s", exc)

    try:
        import vllm.utils.torch_utils as torch_utils_mod

        if hasattr(torch_utils_mod, "supports_xpu_graph") and not getattr(
            torch_utils_mod.supports_xpu_graph, "_is_a7x0_wrapped", False
        ):
            orig_supports_xpu_graph = torch_utils_mod.supports_xpu_graph

            def _a7x0_supports_xpu_graph() -> bool:
                from vllm.platforms import current_platform

                if getattr(current_platform, "is_xe_hpg", lambda: False)():
                    allow = os.environ.get(
                        "VLLM_A7X0_ENABLE_XPU_GRAPH", "0"
                    ).strip().lower() in ("1", "true", "yes", "on")
                    if not allow:
                        return False
                return bool(orig_supports_xpu_graph())

            _a7x0_supports_xpu_graph._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            torch_utils_mod.supports_xpu_graph = _a7x0_supports_xpu_graph

            try:
                import vllm.v1.worker.xpu_model_runner as xpu_runner_mod

                if hasattr(xpu_runner_mod, "supports_xpu_graph"):
                    xpu_runner_mod.supports_xpu_graph = _a7x0_supports_xpu_graph
            except Exception:
                pass
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime XPU Graph guard: %s", exc)

    try:
        import vllm.model_executor.layers.rotary_embedding.base as rope_base_mod

        rope_cls = getattr(rope_base_mod, "RotaryEmbedding", None)
        if rope_cls is None or not hasattr(rope_cls, "forward_xpu"):
            rope_cls = getattr(rope_base_mod, "RotaryEmbeddingBase", None)
        if (
            rope_cls is not None
            and hasattr(rope_cls, "forward_xpu")
            and not getattr(rope_cls.forward_xpu, "_is_a7x0_wrapped", False)
        ):
            orig_rope_xpu = rope_cls.forward_xpu

            def _strides_esimd_ok(t: Any) -> bool:
                stride_fn = getattr(t, "stride", None)
                if not callable(stride_fn):
                    return bool(t.is_contiguous()) if hasattr(t, "is_contiguous") else True
                strides = stride_fn()
                if not strides or strides[-1] != 1:
                    return False
                return all(s % 8 == 0 for s in strides[:-1])

            def _a7x0_rope_forward_xpu(
                self,
                positions: torch.Tensor,
                query: torch.Tensor,
                key: torch.Tensor | None = None,
            ):
                from vllm.platforms import current_platform

                if getattr(current_platform, "is_xe_hpg", lambda: False)():
                    rot_dim = int(getattr(self, "rotary_dim", self.head_size))
                    head_size = int(self.head_size)
                    cos_sin = self._match_cos_sin_cache_dtype(query)
                    pos_ndim = _tensor_ndim(positions)
                    q_ndim = _tensor_ndim(query)
                    k_ndim = _tensor_ndim(key) if key is not None else 2
                    num_tokens = int(positions.shape[0]) if pos_ndim == 1 else 0
                    shapes_ok = (
                        pos_ndim == 1
                        and q_ndim in (2, 3)
                        and k_ndim in (2, 3)
                        and num_tokens > 0
                        and int(query.shape[0]) == num_tokens
                        and (key is None or int(key.shape[0]) == num_tokens)
                        and head_size > 0
                        and head_size % 8 == 0
                    )
                    is_fp16 = query.dtype == torch.float16 and cos_sin.dtype == torch.float16
                    if key is not None:
                        is_fp16 = is_fp16 and (key.dtype == torch.float16)
                    same_dev = (
                        _same_device(query, positions)
                        and _same_device(query, cos_sin)
                        and _same_device(query, key)
                    )
                    pos_contig = (
                        positions.is_contiguous()
                        if hasattr(positions, "is_contiguous")
                        else True
                    )
                    inner_contig = (
                        shapes_ok
                        and same_dev
                        and _strides_esimd_ok(query)
                        and (key is None or _strides_esimd_ok(key))
                        and cos_sin.is_contiguous()
                        and pos_contig
                        and _is_16b_aligned(query, key, cos_sin, positions)
                    )
                    if (
                        select_rotary_backend(
                            num_tokens,
                            rot_dim,
                            head_size,
                            is_fp16=is_fp16,
                            is_contiguous=inner_contig,
                        )
                        == "a7x0_esimd_rope"
                    ):
                        torch.ops._a7x0_C.esimd_rotary_embedding(
                            positions,
                            query,
                            key,
                            head_size,
                            cos_sin,
                            bool(self.is_neox_style),
                        )
                        return query, key
                return orig_rope_xpu(self, positions, query, key)

            _a7x0_rope_forward_xpu._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            rope_cls.forward_xpu = _a7x0_rope_forward_xpu  # type: ignore[method-assign]
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime RoPE decode hook: %s", exc)

    install_quant_and_moe_oracle_fallbacks()


def _is_dg2_fp8_disabled() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_xpu() and (
        not current_platform.supports_fp8()
        or getattr(current_platform, "is_xe_hpg", lambda: False)()
    )


def _guard_xpu_classmethod(
    cls_obj: type[Any], reason: str, *, method_name: str = "is_supported"
) -> None:
    raw_attr = cls_obj.__dict__.get(method_name)
    if raw_attr is None:
        return
    orig_func = (
        raw_attr.__func__
        if isinstance(raw_attr, (classmethod, staticmethod))
        else raw_attr
    )
    if getattr(orig_func, "_is_a7x0_wrapped", False):
        return
    is_static = isinstance(raw_attr, staticmethod)

    def _wrapped(*args: Any, **kwargs: Any):
        if _is_dg2_fp8_disabled():
            return False, reason
        return orig_func(*args, **kwargs)

    _wrapped._is_a7x0_wrapped = True  # type: ignore[attr-defined]
    if is_static:
        setattr(cls_obj, method_name, staticmethod(_wrapped))
    else:
        setattr(cls_obj, method_name, classmethod(_wrapped))


def install_quant_and_moe_oracle_fallbacks() -> None:
    """Ensure FP8/MXFP4/MXFP8 linear kernels & MoE oracles degrade cleanly on DG2."""
    # 1. Gate XPU, native torch._scaled_mm, and Triton block-scaled FP8 linear kernels
    #    (keep XPUW8A16FP8LinearKernel intact for static per-tensor/channel W8A16)
    try:
        from vllm.model_executor.kernels.linear.scaled_mm import xpu as smm_xpu

        _guard_xpu_classmethod(
            smm_xpu.XPUW8A8FP8LinearKernel,
            "XPUW8A8FP8Linear requires hardware FP8 (disabled on Arc A7X0 / DG2)",
        )
        _guard_xpu_classmethod(
            smm_xpu.XPUFp8BlockScaledMMKernel,
            "XPUFp8BlockScaledMM requires hardware FP8 (disabled on Arc A7X0 / DG2)",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime scaled_mm.xpu hook: %s", exc)

    try:
        from vllm.model_executor.kernels.linear.scaled_mm import pytorch as smm_pt

        if hasattr(smm_pt, "_supports_torch_fp8_scaled_mm") and not getattr(
            smm_pt._supports_torch_fp8_scaled_mm, "_is_a7x0_wrapped", False
        ):
            orig_supports_pt = smm_pt._supports_torch_fp8_scaled_mm

            def _a7x0_supports_torch_fp8_scaled_mm() -> bool:
                if _is_dg2_fp8_disabled():
                    return False
                return bool(orig_supports_pt())

            _a7x0_supports_torch_fp8_scaled_mm._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            smm_pt._supports_torch_fp8_scaled_mm = _a7x0_supports_torch_fp8_scaled_mm

        _guard_xpu_classmethod(
            smm_pt.BlockWiseTorchFP8ScaledMMLinearKernel,
            "BlockWiseTorchFP8ScaledMM requires hardware FP8 (disabled on Arc A7X0 / DG2).",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime scaled_mm.pytorch hook: %s", exc)

    try:
        from vllm.model_executor.kernels.linear.scaled_mm import triton as smm_triton

        _guard_xpu_classmethod(
            smm_triton.TritonFp8BlockScaledMMKernel,
            "TritonFp8BlockScaledMM requires hardware FP8 (disabled on Arc A7X0 / DG2).",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime scaled_mm.triton hook: %s", exc)

    # 2. Gate XPU & Torch MXFP4 / MXFP8 linear kernels (fallback to Emulation)
    try:
        from vllm.model_executor.kernels.linear.mxfp4 import xpu as mxfp4_xpu

        _guard_xpu_classmethod(
            mxfp4_xpu.XPUMxFp4LinearKernel,
            "XPUMxFp4 requires Xe2+ FP4 support (disabled on Arc A7X0 / DG2)",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime mxfp4.xpu hook: %s", exc)

    try:
        from vllm.model_executor.kernels.linear.mxfp4 import pytorch as mxfp4_pt

        _guard_xpu_classmethod(
            mxfp4_pt.TorchMxFp4LinearKernel,
            "TorchMxFp4 requires Xe2+ FP4 support (disabled on Arc A7X0 / DG2)",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime mxfp4.pytorch hook: %s", exc)

    try:
        from vllm.model_executor.kernels.linear.mxfp8 import xpu as mxfp8_xpu

        _guard_xpu_classmethod(
            mxfp8_xpu.XPUMxFp8LinearKernel,
            "XPUMxFp8 requires hardware FP8 (disabled on Arc A7X0 / DG2)",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime mxfp8.xpu hook: %s", exc)

    try:
        from vllm.model_executor.kernels.linear.mxfp8 import pytorch as mxfp8_pt

        _guard_xpu_classmethod(
            mxfp8_pt.TorchMxFp8LinearKernel,
            "TorchMxFp8 requires hardware FP8 (disabled on Arc A7X0 / DG2)",
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime mxfp8.pytorch hook: %s", exc)

    # 3. Gate MoE FP8 / WNA16 / MXFP4 backend priority & XPUExperts on SYCL-TLA
    try:
        from vllm.model_executor.layers.fused_moe.experts import xpu_moe

        raw_supp = xpu_moe.XPUExperts.__dict__.get("_supports_current_device")
        if raw_supp is not None:
            orig_supp = raw_supp.__func__ if isinstance(raw_supp, staticmethod) else raw_supp
            if not getattr(orig_supp, "_is_a7x0_wrapped", False):

                def _a7x0_xpu_experts_supported() -> bool:
                    from vllm.platforms import current_platform

                    if current_platform.is_xpu() and not getattr(
                        current_platform, "supports_sycl_tla", lambda: True
                    )():
                        return False
                    return bool(orig_supp())

                _a7x0_xpu_experts_supported._is_a7x0_wrapped = True  # type: ignore[attr-defined]
                xpu_moe.XPUExperts._supports_current_device = staticmethod(  # type: ignore[assignment]
                    _a7x0_xpu_experts_supported
                )
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime XPUExperts guard hook: %s", exc)

    try:
        from vllm.model_executor.layers.fused_moe.oracle import fp8 as moe_fp8

        if hasattr(moe_fp8, "_get_priority_backends") and not getattr(
            moe_fp8._get_priority_backends, "_is_a7x0_wrapped", False
        ):
            orig_fp8_prio = moe_fp8._get_priority_backends

            def _a7x0_fp8_priority_backends(moe_config, weight_key, activation_key):
                from vllm.platforms import current_platform

                backends = list(orig_fp8_prio(moe_config, weight_key, activation_key))
                if (
                    current_platform.is_xpu()
                    and not getattr(current_platform, "supports_sycl_tla", lambda: True)()
                    and moe_fp8.Fp8MoeBackend.TRITON in backends
                ):
                    backends.insert(
                        0, backends.pop(backends.index(moe_fp8.Fp8MoeBackend.TRITON))
                    )
                return backends

            _a7x0_fp8_priority_backends._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            moe_fp8._get_priority_backends = _a7x0_fp8_priority_backends
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime fp8 MoE priority hook: %s", exc)

    try:
        from vllm.model_executor.layers.fused_moe.oracle import int_wna16 as moe_wna16

        if hasattr(moe_wna16, "_get_priority_backends") and not getattr(
            moe_wna16._get_priority_backends, "_is_a7x0_wrapped", False
        ):
            orig_wna16_prio = moe_wna16._get_priority_backends

            def _a7x0_wna16_priority_backends():
                from vllm.platforms import current_platform

                if current_platform.is_xpu() and not getattr(
                    current_platform, "supports_sycl_tla", lambda: True
                )():
                    return [moe_wna16.WNA16MoEBackend.TRITON]
                return orig_wna16_prio()

            _a7x0_wna16_priority_backends._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            moe_wna16._get_priority_backends = _a7x0_wna16_priority_backends
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime int_wna16 MoE priority hook: %s", exc)

    try:
        from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as moe_mxfp4

        if hasattr(moe_mxfp4, "_get_priority_backends") and not getattr(
            moe_mxfp4._get_priority_backends, "_is_a7x0_wrapped", False
        ):
            orig_mxfp4_prio = moe_mxfp4._get_priority_backends

            def _a7x0_mxfp4_priority_backends():
                from vllm.platforms import current_platform

                if current_platform.is_xpu() and not getattr(
                    current_platform, "supports_sycl_tla", lambda: True
                )():
                    return [moe_mxfp4.Mxfp4MoeBackend.EMULATION]
                return orig_mxfp4_prio()

            _a7x0_mxfp4_priority_backends._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            moe_mxfp4._get_priority_backends = _a7x0_mxfp4_priority_backends

        if hasattr(moe_mxfp4, "_get_priority_backends_for_gpt_oss") and not getattr(
            moe_mxfp4._get_priority_backends_for_gpt_oss, "_is_a7x0_wrapped", False
        ):
            orig_gpt_oss_prio = moe_mxfp4._get_priority_backends_for_gpt_oss

            def _a7x0_gpt_oss_mxfp4_priority_backends():
                from vllm.platforms import current_platform

                if current_platform.is_xpu() and not getattr(
                    current_platform, "supports_sycl_tla", lambda: True
                )():
                    return [moe_mxfp4.Mxfp4MoeBackend.EMULATION]
                return orig_gpt_oss_prio()

            _a7x0_gpt_oss_mxfp4_priority_backends._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            moe_mxfp4._get_priority_backends_for_gpt_oss = (
                _a7x0_gpt_oss_mxfp4_priority_backends
            )

        if hasattr(moe_mxfp4, "select_mxfp4_moe_backend") and not getattr(
            moe_mxfp4.select_mxfp4_moe_backend, "_is_a7x0_wrapped", False
        ):
            orig_select_mxfp4 = moe_mxfp4.select_mxfp4_moe_backend

            def _a7x0_select_mxfp4_moe_backend(config, activation_key=None):
                from vllm.platforms import current_platform

                backend, kernel_cls = orig_select_mxfp4(
                    config, activation_key=activation_key
                )
                if (
                    current_platform.is_xpu()
                    and not getattr(current_platform, "supports_sycl_tla", lambda: True)()
                    and backend == moe_mxfp4.Mxfp4MoeBackend.XPU
                ):
                    raise ValueError(
                        "MXFP4 MoE XPU SYCL-TLA backend is unsupported on Intel Arc "
                        "A7X0 (DG2 / Xe-HPG)."
                    )
                return backend, kernel_cls

            _a7x0_select_mxfp4_moe_backend._is_a7x0_wrapped = True  # type: ignore[attr-defined]
            moe_mxfp4.select_mxfp4_moe_backend = _a7x0_select_mxfp4_moe_backend
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime mxfp4 MoE priority hook: %s", exc)


def select_silu_and_mul_backend(
    num_tokens: int,
    hidden_d: int,
    *,
    is_fp16: bool = True,
    is_contiguous: bool = True,
) -> str:
    """Choose SwiGLU (`silu_and_mul`) backend on Arc A7X0."""
    use_esimd = os.environ.get("VLLM_A7X0_ESIMD_ACT_ROPE", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if (
        use_esimd
        and is_fp16
        and is_contiguous
        and 1 <= num_tokens <= 8
        and hidden_d >= 16
        and hidden_d % 8 == 0
        and hasattr(torch.ops, "_a7x0_C")
        and hasattr(torch.ops._a7x0_C, "esimd_silu_and_mul")
    ):
        return "a7x0_esimd_silu_mul"
    return "native_silu_mul"


def select_rotary_backend(
    num_tokens: int,
    rotary_dim: int,
    head_size: int,
    *,
    is_fp16: bool = True,
    is_contiguous: bool = True,
) -> str:
    """Choose Rotary Position Embedding backend on Arc A7X0 decode."""
    use_esimd = os.environ.get("VLLM_A7X0_ESIMD_ACT_ROPE", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if (
        use_esimd
        and is_fp16
        and is_contiguous
        and 1 <= num_tokens <= 8
        and rotary_dim >= 16
        and rotary_dim <= min(head_size, 256)
        and (rotary_dim % 16 == 0)
        and hasattr(torch.ops, "_a7x0_C")
        and hasattr(torch.ops._a7x0_C, "esimd_rotary_embedding")
    ):
        return "a7x0_esimd_rope"
    return "native_rope"


def a7x0_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """Execute SwiGLU `silu(x[..., :d]) * x[..., d:]` using ESIMD when eligible."""
    hidden_d = int(x.shape[-1]) // 2
    num_tokens = int(x.numel()) // int(x.shape[-1]) if int(x.shape[-1]) > 0 else 0
    if (
        select_silu_and_mul_backend(
            num_tokens,
            hidden_d,
            is_fp16=(x.dtype == torch.float16),
            is_contiguous=(x.is_contiguous() and _is_16b_aligned(x)),
        )
        == "a7x0_esimd_silu_mul"
    ):
        out_shape = x.shape[:-1] + (hidden_d,)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        return torch.ops._a7x0_C.esimd_silu_and_mul(x, out)

    import torch.nn.functional as F

    return F.silu(x[..., :hidden_d]) * x[..., hidden_d:]


def register_silu_and_mul_oot_override() -> bool:
    """Register OOT SiluAndMul override routing small-M decode FP16 ops to ESIMD."""
    try:
        from vllm.model_executor.custom_op import CustomOp, op_registry_oot
        from vllm.model_executor.layers.activation import SiluAndMul
    except Exception as exc:  # pragma: no cover - defensive import guard
        logger.debug("Skipping SiluAndMul OOT registration: %s", exc)
        return False

    reg_name = "SiluAndMul"
    if reg_name in op_registry_oot:
        return True

    orig_op_name = getattr(SiluAndMul, "name", "silu_and_mul")

    @CustomOp.register_oot(name=reg_name)
    class SiluAndMulA7X0(SiluAndMul):
        """Dispatch small-M FP16 SwiGLU activation to native ESIMD kernel."""

        def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
            d = int(x.shape[-1]) // 2
            num_tokens = int(x.numel()) // int(x.shape[-1]) if int(x.shape[-1]) > 0 else 0
            if (
                select_silu_and_mul_backend(
                    num_tokens,
                    d,
                    is_fp16=(x.dtype == torch.float16),
                    is_contiguous=(x.is_contiguous() and _is_16b_aligned(x)),
                )
                == "a7x0_esimd_silu_mul"
            ):
                out_shape = x.shape[:-1] + (d,)
                out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
                return torch.ops._a7x0_C.esimd_silu_and_mul(x, out)
            return super().forward_xpu(x)

    # Preserve upstream CustomOp registry name so `-cc.custom_ops +silu_and_mul` matches
    SiluAndMulA7X0.name = orig_op_name
    logger.info_once("Arc A7X0: registered SiluAndMulA7X0 OOT ESIMD decode dispatcher.")
    return True


def register_rmsnorm_oot_override() -> bool:
    """Register OOT RMSNorm override routing small-M decode FP16 ops to ESIMD."""
    try:
        from vllm import envs as vllm_envs
        from vllm.model_executor.custom_op import CustomOp, op_registry_oot
        from vllm.model_executor.layers.layernorm import RMSNorm
    except Exception as exc:  # pragma: no cover - defensive import guard
        logger.debug("Skipping RMSNorm OOT registration: %s", exc)
        return False

    reg_name = "RMSNorm"
    if reg_name in op_registry_oot:
        return True

    orig_op_name = getattr(RMSNorm, "name", "rms_norm")

    @CustomOp.register_oot(name=reg_name)
    class RMSNormA7X0(RMSNorm):
        """Dispatch small-M FP16 RMSNorm/FusedAddRMSNorm to native ESIMD kernels."""

        def forward_xpu(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            if getattr(vllm_envs, "VLLM_BATCH_INVARIANT", False):
                return super().forward_xpu(x, residual)

            hidden_size = int(x.shape[-1])
            num_tokens = int(x.numel()) // hidden_size if hidden_size > 0 else 0
            if not 1 <= num_tokens <= 8 or getattr(self, "variance_size_override", None) is not None:
                return super().forward_xpu(x, residual)
            w = (
                self.weight.data
                if (
                    getattr(self, "pass_weight_add", True)
                    if residual is not None
                    else getattr(self, "pass_weight", True)
                )
                else None
            )
            is_fp16 = x.dtype == torch.float16 and (
                residual is None or residual.dtype == torch.float16
            )
            is_contig = (
                x.is_contiguous()
                and (residual is None or residual.is_contiguous())
                and _same_device(x, residual)
                and _is_16b_aligned(x, residual)
                and _is_weight_esimd_compatible(w, hidden_size, x)
            )
            if (
                select_rmsnorm_backend(
                    num_tokens,
                    hidden_size,
                    is_fp16=is_fp16,
                    is_contiguous=is_contig,
                )
                == "a7x0_esimd_rmsnorm"
            ):
                if residual is not None:
                    return _esimd_fused_add_rms_norm(x, residual, w, self.variance_epsilon)
                return _esimd_rms_norm(x, w, self.variance_epsilon)

            return super().forward_xpu(x, residual)

    # Preserve upstream CustomOp registry name so `-cc.custom_ops +rms_norm` matches
    RMSNormA7X0.name = orig_op_name
    logger.info_once("Arc A7X0: registered RMSNormA7X0 OOT ESIMD decode dispatcher.")
    return True


def install_triton_dg2_slm_guard() -> bool:
    """Guard unpatched upstream Triton unified_attention against DG2 64 KiB SLM OOM.

    When ``patches/vllm/0003-a7x0-triton-grf-configs.patch`` is already applied,
    ``_is_xpu_dg2_platform`` is present on ``triton_unified_attention`` and handles
    clamping directly. When running on stock/published ``vllm 0.34.0+xpu`` with
    only the OOT plugin installed, this guard ensures ``TILE_SIZE``, ``num_warps``,
    and ``num_stages`` stay within DG2's 65,536 B shared-memory hardware limit
    (fixing Gemma 4 512-head FP16 ``Required: 81920, Hardware limit: 65536``).
    """
    try:
        import vllm.v1.attention.ops.triton_unified_attention as tua_mod
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping Triton DG2 SLM runtime guard: %s", exc)
        return False

    if hasattr(tua_mod, "_is_xpu_dg2_platform"):
        return True

    from .triton_a7x0_config import (
        DG2_MAX_SLM_BYTES,
        estimate_triton_unified_attn_slm_bytes,
        get_dg2_triton_attn_config,
        maybe_run_dg2_chunked_unified_attention,
    )

    def _is_dg2_runtime() -> bool:
        from vllm.platforms import current_platform

        return current_platform.is_xpu() and getattr(
            current_platform, "is_xe_hpg", lambda: False
        )()

    orig_get_tile = getattr(tua_mod, "_get_tile_size", None)
    if callable(orig_get_tile) and not getattr(orig_get_tile, "_is_a7x0_wrapped", False):

        def _a7x0_get_tile_size(
            head_size: int,
            sliding_window: int,
            element_size: int,
            is_prefill: bool,
        ) -> int:
            if _is_dg2_runtime():
                hs_padded = 1 << max(0, int(head_size) - 1).bit_length()
                cfg = get_dg2_triton_attn_config(
                    head_size_padded=hs_padded,
                    max_seqlen_q=64 if is_prefill else 1,
                    is_3d=not is_prefill,
                    element_size=int(element_size),
                    is_fp8_kv=False,
                )
                return cfg.tile_size
            return orig_get_tile(head_size, sliding_window, element_size, is_prefill)

        _a7x0_get_tile_size._is_a7x0_wrapped = True  # type: ignore[attr-defined]
        tua_mod._get_tile_size = _a7x0_get_tile_size  # type: ignore[attr-defined]

    orig_kernel = getattr(tua_mod, "kernel_unified_attention", None)
    if orig_kernel is not None and not getattr(orig_kernel, "_is_a7x0_dg2_proxy", False):

        class _DG2TritonKernelProxy:
            _is_a7x0_dg2_proxy = True

            def __init__(self, target: Any) -> None:
                self._target = target

            def __getitem__(self, grid: Any):
                launcher = self._target[grid]

                def _dg2_launch(*args: Any, **kwargs: Any):
                    if _is_dg2_runtime() and "HEAD_SIZE_PADDED" in kwargs:
                        hs_padded = int(kwargs["HEAD_SIZE_PADDED"])
                        is_3d = bool(kwargs.get("IS_3D", False))
                        block_m = int(kwargs.get("BLOCK_M", 16))
                        q_tensor = kwargs.get("query_ptr")
                        elem_size = (
                            int(q_tensor.element_size())
                            if hasattr(q_tensor, "element_size")
                            else 2
                        )
                        kv_mode = kwargs.get("KV_QUANT_MODE")
                        is_fp8_kv = "FP8_PER_TENSOR" in str(kv_mode)
                        cfg = get_dg2_triton_attn_config(
                            head_size_padded=hs_padded,
                            max_seqlen_q=1 if is_3d else 64,
                            is_3d=is_3d,
                            element_size=elem_size,
                            is_fp8_kv=is_fp8_kv,
                            block_m_hint=block_m,
                        )
                        cur_tile = int(kwargs.get("TILE_SIZE", cfg.tile_size))
                        if cur_tile > cfg.tile_size:
                            kwargs["TILE_SIZE"] = cfg.tile_size
                            cur_tile = cfg.tile_size
                        kwargs["num_warps"] = cfg.num_warps
                        kwargs["num_stages"] = cfg.num_stages
                        req_slm = estimate_triton_unified_attn_slm_bytes(
                            head_size_padded=hs_padded,
                            tile_size=cur_tile,
                            element_size=elem_size,
                            block_m=block_m,
                            num_stages=cfg.num_stages,
                        )
                        if req_slm > DG2_MAX_SLM_BYTES:
                            raise ValueError(
                                f"Triton unified_attention exceeds DG2 64 KiB shared "
                                f"memory limit: required={req_slm} B > {DG2_MAX_SLM_BYTES} B "
                                f"(HEAD_SIZE_PADDED={hs_padded}, BLOCK_M={block_m}, "
                                f"TILE_SIZE={cur_tile}, element_size={elem_size})."
                            )
                    return launcher(*args, **kwargs)

                return _dg2_launch

            def __getattr__(self, name: str) -> Any:
                return getattr(self._target, name)

        tua_mod.kernel_unified_attention = _DG2TritonKernelProxy(orig_kernel)  # type: ignore[attr-defined]

    orig_unified = getattr(tua_mod, "unified_attention", None)
    if callable(orig_unified) and not getattr(orig_unified, "_is_a7x0_wrapped", False):
        import inspect
        import threading

        _tls = threading.local()
        try:
            _sig = inspect.signature(orig_unified)
        except Exception:
            _sig = None

        def _a7x0_unified_attention(*args: Any, **kwargs: Any):
            if _is_dg2_runtime() and not getattr(_tls, "in_subchunk", False):
                bound_args: dict[str, Any] | None = None
                if _sig is not None:
                    try:
                        b = _sig.bind(*args, **kwargs)
                        b.apply_defaults()
                        bound_args = dict(b.arguments)
                    except Exception:
                        bound_args = None
                elif not args:
                    bound_args = dict(kwargs)

                if bound_args is not None and all(
                    key in bound_args
                    for key in (
                        "q",
                        "k",
                        "v",
                        "out",
                        "cu_seqlens_q",
                        "max_seqlen_q",
                        "seqused_k",
                        "max_seqlen_k",
                        "window_size",
                        "block_table",
                        "causal",
                    )
                ):
                    extra = {
                        k_name: v_val
                        for k_name, v_val in bound_args.items()
                        if k_name
                        not in (
                            "q",
                            "k",
                            "v",
                            "out",
                            "cu_seqlens_q",
                            "max_seqlen_q",
                            "seqused_k",
                            "max_seqlen_k",
                            "window_size",
                            "block_table",
                            "causal",
                            "q_descale",
                            "k_descale",
                            "v_descale",
                            "qq_bias",
                            "mm_prefix_range",
                            "rswa_prefix_lens",
                            "rswa_window",
                            "chunk_lookback",
                        )
                    }
                    _tls.in_subchunk = True
                    try:
                        handled = maybe_run_dg2_chunked_unified_attention(
                            orig_unified,
                            q=bound_args["q"],
                            k=bound_args["k"],
                            v=bound_args["v"],
                            out=bound_args["out"],
                            cu_seqlens_q=bound_args["cu_seqlens_q"],
                            max_seqlen_q=bound_args["max_seqlen_q"],
                            seqused_k=bound_args["seqused_k"],
                            max_seqlen_k=bound_args["max_seqlen_k"],
                            window_size=bound_args["window_size"],
                            block_table=bound_args["block_table"],
                            causal=bound_args["causal"],
                            q_descale=bound_args.get("q_descale"),
                            k_descale=bound_args.get("k_descale"),
                            v_descale=bound_args.get("v_descale"),
                            qq_bias=bound_args.get("qq_bias"),
                            mm_prefix_range=bound_args.get("mm_prefix_range"),
                            rswa_prefix_lens=bound_args.get("rswa_prefix_lens"),
                            rswa_window=bound_args.get("rswa_window"),
                            chunk_lookback=bound_args.get("chunk_lookback", -1),
                            extra_kwargs=extra,
                        )
                        if handled:
                            return None
                    finally:
                        _tls.in_subchunk = False
            return orig_unified(*args, **kwargs)

        _a7x0_unified_attention._is_a7x0_wrapped = True  # type: ignore[attr-defined]
        tua_mod.unified_attention = _a7x0_unified_attention  # type: ignore[attr-defined]
        try:
            import vllm.v1.attention.backends.triton_attn as triton_attn_mod

            if getattr(triton_attn_mod, "unified_attention", None) is orig_unified:
                triton_attn_mod.unified_attention = _a7x0_unified_attention  # type: ignore[attr-defined]
        except Exception:
            pass

    return True


def register_all_a7x0_ops() -> None:
    global _ROUTING_REGISTERED
    if _ROUTING_REGISTERED:
        return

    from .host_ple import install_host_ple_hook
    from .platform import install_a7x0_memory_accounting

    install_a7x0_memory_accounting()
    install_host_ple_hook()

    try:
        import vllm_intel_a7x0._a7x0_C  # noqa: F401

        logger.info_once("Loaded native vllm_intel_a7x0._a7x0_C SYCL/ESIMD ops.")
        if hasattr(torch.ops._a7x0_C, "xmx_w8a8"):
            from .int8_linear import register_dg2_int8_kernel

            register_dg2_int8_kernel()
    except ImportError:
        logger.debug(
            "Native _a7x0_C extension not built; running with Triton + oneDNN backends."
        )

    register_gdn_triton_override()
    register_rmsnorm_oot_override()
    register_silu_and_mul_oot_override()
    install_runtime_dispatch_fallbacks()
    install_triton_dg2_slm_guard()
    _ROUTING_REGISTERED = True
