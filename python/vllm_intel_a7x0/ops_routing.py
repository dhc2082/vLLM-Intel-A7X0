"""Out-of-tree custom op & layer routing for Intel Arc A7X0 (DG2 / Xe-HPG)."""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ROUTING_REGISTERED = False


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
    FP16 tensors (`hidden_size >= 16`) avoid PyTorch/Triton launch overhead by
    routing to `_a7x0_C.esimd_fused_add_rmsnorm` / `_a7x0_C.esimd_rmsnorm`.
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
        and hasattr(torch.ops, "_a7x0_C")
        and hasattr(torch.ops._a7x0_C, "esimd_fused_add_rmsnorm")
        and hasattr(torch.ops._a7x0_C, "esimd_rmsnorm")
    ):
        return "a7x0_esimd_rmsnorm"
    return "native_rmsnorm"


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
    is_contig = hidden_states.is_contiguous() and residual.is_contiguous()

    if (
        select_rmsnorm_backend(
            num_tokens,
            hidden_size,
            is_fp16=is_fp16,
            is_contiguous=is_contig,
        )
        == "a7x0_esimd_rmsnorm"
    ):
        torch.ops._a7x0_C.esimd_fused_add_rmsnorm(
            hidden_states,
            residual,
            weight,
            float(eps),
        )
        return hidden_states, residual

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
    if (
        select_rmsnorm_backend(
            num_tokens,
            hidden_size,
            is_fp16=(x.dtype == torch.float16),
            is_contiguous=x.is_contiguous(),
        )
        == "a7x0_esimd_rmsnorm"
    ):
        output = torch.empty_like(x)
        return torch.ops._a7x0_C.esimd_rmsnorm(x, weight, output, float(eps))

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
        from .linear_dispatch import a7x0_wna16_apply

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
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping runtime XPU Graph guard: %s", exc)


    try:
        import vllm.model_executor.layers.rotary_embedding.base as rope_base_mod

        rope_cls = rope_base_mod.RotaryEmbeddingBase
        if not getattr(rope_cls.forward_xpu, "_is_a7x0_wrapped", False):
            orig_rope_xpu = rope_cls.forward_xpu

            def _a7x0_rope_forward_xpu(
                self,
                positions: torch.Tensor,
                query: torch.Tensor,
                key: torch.Tensor | None = None,
            ):
                from vllm.platforms import current_platform

                if getattr(current_platform, "is_xe_hpg", lambda: False)():
                    rot_dim = int(getattr(self, "rotary_dim", self.head_size))
                    cos_sin = self._match_cos_sin_cache_dtype(query)
                    num_tokens = int(query.shape[0]) if query.ndim >= 1 else 0
                    is_fp16 = query.dtype == torch.float16 and cos_sin.dtype == torch.float16
                    if key is not None:
                        is_fp16 = is_fp16 and (key.dtype == torch.float16)
                    inner_contig = query.stride(-1) == 1 and (
                        key is None or key.stride(-1) == 1
                    )
                    if (
                        select_rotary_backend(
                            num_tokens,
                            rot_dim,
                            int(self.head_size),
                            is_fp16=is_fp16,
                            is_contiguous=inner_contig and cos_sin.is_contiguous(),
                        )
                        == "a7x0_esimd_rope"
                    ):
                        torch.ops._a7x0_C.esimd_rotary_embedding(
                            positions,
                            query,
                            key,
                            int(self.head_size),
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
    # 1. Gate XPU & native torch._scaled_mm FP8 linear kernels (keep W8A16 intact)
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

    # 3. Gate MoE FP8 / MXFP4 backend priority & XPUExperts on SYCL-TLA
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
        and rotary_dim >= 2
        and rotary_dim <= min(head_size, 256)
        and (rotary_dim % 2 == 0)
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
            is_contiguous=x.is_contiguous(),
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

    reg_name = "silu_and_mul"
    if reg_name in op_registry_oot:
        return True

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
                    is_contiguous=x.is_contiguous(),
                )
                == "a7x0_esimd_silu_mul"
            ):
                out_shape = x.shape[:-1] + (d,)
                out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
                return torch.ops._a7x0_C.esimd_silu_and_mul(x, out)
            return super().forward_xpu(x)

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

    reg_name = "rms_norm"
    if reg_name in op_registry_oot:
        return True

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
            has_var_override = (
                getattr(self, "variance_size_override", None) is not None
            )
            is_fp16 = x.dtype == torch.float16 and (
                residual is None or residual.dtype == torch.float16
            )
            is_contig = x.is_contiguous() and (
                residual is None or residual.is_contiguous()
            )
            if (
                select_rmsnorm_backend(
                    num_tokens,
                    hidden_size,
                    is_fp16=is_fp16,
                    is_contiguous=is_contig,
                    has_variance_override=has_var_override,
                )
                == "a7x0_esimd_rmsnorm"
            ):
                if residual is not None:
                    w = self.weight.data if getattr(self, "pass_weight_add", True) else None
                    return a7x0_fused_add_rms_norm(
                        x, residual, w, eps=self.variance_epsilon
                    )
                w = self.weight.data if getattr(self, "pass_weight", True) else None
                return a7x0_rms_norm(x, w, eps=self.variance_epsilon)

            return super().forward_xpu(x, residual)

    logger.info_once("Arc A7X0: registered RMSNormA7X0 OOT ESIMD decode dispatcher.")
    return True


def register_all_a7x0_ops() -> None:
    global _ROUTING_REGISTERED
    if _ROUTING_REGISTERED:
        return

    try:
        import vllm_intel_a7x0._a7x0_C  # noqa: F401

        logger.info_once("Loaded native vllm_intel_a7x0._a7x0_C SYCL/ESIMD ops.")
    except ImportError:
        logger.debug(
            "Native _a7x0_C extension not built; running with Triton + oneDNN backends."
        )

    register_gdn_triton_override()
    register_rmsnorm_oot_override()
    register_silu_and_mul_oot_override()
    install_runtime_dispatch_fallbacks()
    _ROUTING_REGISTERED = True
