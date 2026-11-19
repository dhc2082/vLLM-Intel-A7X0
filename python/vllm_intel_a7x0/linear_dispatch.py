"""Linear layer dispatch (FP16 & W4A16) for Intel Arc A7X0 (DG2 / Xe-HPG)."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

logger = init_logger(__name__)

_ESIMD_DECODE_MAX_M = 4


def _esimd_gemv_enabled() -> bool:
    return os.environ.get("VLLM_A7X0_ENABLE_ESIMD_GEMV", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def has_esimd_fp16_gemv() -> bool:
    return hasattr(torch.ops, "_a7x0_C") and hasattr(
        torch.ops._a7x0_C, "esimd_gemv_fp16"
    )


def has_esimd_w4a16_gemv() -> bool:
    return hasattr(torch.ops, "_a7x0_C") and hasattr(
        torch.ops._a7x0_C, "esimd_gemv_w4a16"
    )


def a7x0_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch decode (1 <= M <= 4) FP16 linear to ESIMD GEMV when available."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m, k = x_2d.shape

    if (
        _esimd_gemv_enabled()
        and has_esimd_fp16_gemv()
        and 1 <= m <= _ESIMD_DECODE_MAX_M
        and k % 32 == 0
        and x_2d.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.dim() == 2
        and weight.shape[1] == k
        and weight.is_contiguous()
    ):
        n = weight.shape[0]
        x_in = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        bias_in = (
            None
            if bias is None
            else (bias if bias.is_contiguous() else bias.contiguous())
        )
        out = torch.empty((m, n), dtype=torch.float16, device=x_in.device)
        torch.ops._a7x0_C.esimd_gemv_fp16(x_in, weight, bias_in, out)
        return out.reshape(*orig_shape[:-1], n)

    return F.linear(x, weight, bias)


def unpack_n_packed_zp_to_k_packed(w_zp: torch.Tensor, n: int) -> torch.Tensor:
    """Convert oneDNN [n_groups, N // 8] int32 N-packed zero points to [N, (n_groups + 1) // 2] uint8 K-packed nibbles."""
    n_groups = w_zp.shape[0]
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w_zp.device)
    # [n_groups, N // 8, 8] -> [n_groups, N] -> [N, n_groups]
    unpacked = ((w_zp.unsqueeze(-1) >> shifts) & 0xF).reshape(n_groups, -1)[:, :n]
    zp_nk = unpacked.t().contiguous().to(torch.uint8)
    if n_groups % 2 != 0:
        zp_nk = F.pad(zp_nk, (0, 1), value=0)
    even = zp_nk[:, 0::2] & 0xF
    odd = (zp_nk[:, 1::2] & 0xF) << 4
    return (even | odd).contiguous()


def _get_or_prepare_w4a16_esimd_cache(
    kernel: Any,
    layer: torch.nn.Module,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor,
    n: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Prepare/cache [N, K/2] uint8 weights, [N, n_groups] scales, and K-packed ZP."""
    cached = getattr(layer, "_a7x0_esimd_w4a16_cache", None)
    if cached is not None:
        return cached

    if not w_q.is_contiguous() or w_q.dim() != 2 or w_q.shape != (n, k // 8):
        return None

    # Int32 [N, K // 8] contiguous along K maps directly to [N, K // 2] uint8 little-endian nibbles
    w_q_u8 = w_q.view(torch.uint8)
    if w_s.shape == (k // 128, n):
        w_s_nk = w_s.t().contiguous()
    elif w_s.shape == (n, k // 128):
        w_s_nk = w_s if w_s.is_contiguous() else w_s.contiguous()
    else:
        return None

    if w_s_nk.dtype != torch.float16:
        w_s_nk = w_s_nk.to(torch.float16)

    has_zp = bool(getattr(getattr(kernel, "config", None), "zero_points", False))
    w_zp_kp: torch.Tensor | None = None
    if has_zp and w_zp is not None and w_zp.numel() > 1:
        w_zp_kp = unpack_n_packed_zp_to_k_packed(w_zp, n)

    cached = (w_q_u8, w_s_nk, w_zp_kp)
    layer._a7x0_esimd_w4a16_cache = cached
    return cached


def a7x0_wna16_apply(
    kernel: Any,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch Arc A7X0 W4A16 linear: ESIMD GEMV for decode (M<=4), oneDNN for prefill."""
    orig_shape = x.shape
    reshaped_x = x.reshape(-1, orig_shape[-1])
    m, k = reshaped_x.shape
    w_q, w_s, w_zp = kernel._get_weight_params(layer)
    group_size = kernel.config.group_size
    n = w_q.shape[0]

    if (
        _esimd_gemv_enabled()
        and has_esimd_w4a16_gemv()
        and 1 <= m <= _ESIMD_DECODE_MAX_M
        and group_size == 128
        and k % 128 == 0
        and reshaped_x.dtype == torch.float16
    ):
        prepared = _get_or_prepare_w4a16_esimd_cache(
            kernel, layer, w_q, w_s, w_zp, n, k
        )
        if prepared is not None:
            w_q_u8, w_s_nk, w_zp_kp = prepared
            x_in = reshaped_x if reshaped_x.is_contiguous() else reshaped_x.contiguous()
            out = torch.empty((m, n), dtype=torch.float16, device=x_in.device)
            torch.ops._a7x0_C.esimd_gemv_w4a16(
                x_in, w_q_u8, w_s_nk, w_zp_kp, out, group_size
            )
            if bias is not None:
                out.add_(bias)
            return out.reshape(*orig_shape[:-1], n)

    out = torch.ops._xpu_C.int4_gemm_w4a16(
        reshaped_x,
        w_q.t(),
        bias if bias is not None else None,
        w_s,
        w_zp,
        group_size,
        None,
    )
    return out.reshape(*orig_shape[:-1], n)
