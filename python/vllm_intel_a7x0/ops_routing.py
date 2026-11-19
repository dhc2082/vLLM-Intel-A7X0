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
    return hasattr(torch.ops, "_a7x0_C") and (
        hasattr(torch.ops._a7x0_C, "esimd_gemv_w4a16")
        or hasattr(torch.ops._a7x0_C, "esimd_gemv_fp16")
    )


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
    install_runtime_dispatch_fallbacks()
    _ROUTING_REGISTERED = True
