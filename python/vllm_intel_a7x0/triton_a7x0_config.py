# SPDX-License-Identifier: Apache-2.0
"""DG2 (Xe-HPG) 128-GRF Triton kernel tuning configurations for Intel Arc A7X0.

Intel Arc A770 (32 Xe-cores / 512 XVEs) and Arc A750 (28 Xe-cores / 448 XVEs)
share ACM-G10 silicon with:
- 128 GRF register file per hardware thread (vs 256 GRF on Battlemage/Xe2)
- No hardware SPV_INTEL_2d_block_io (block_2d tensor descriptors disabled)
- No async SLM prefetch engines (num_stages > 1 inflates register pressure)

Keeping num_stages=1, num_warps in {2, 4}, and smaller TILE_SIZE values avoids
register spills to scratch memory in Triton Unified Attention.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable


@dataclass(frozen=True)
class DG2TritonAttnConfig:
    """Launch parameters for Triton unified_attention on DG2 128-GRF GPUs."""

    tile_size: int
    num_warps: int
    num_stages: int
    block_m: int | None = None


# Intel Arc A770 / A750 (ACM-G10 / DG2 / Xe-HPG) workgroup SLM limit: 64 KiB
DG2_MAX_SLM_BYTES = 65536

# Per-launch attention work budget (max_seqlen_q * effective_k * head_size_padded)
# for DG2 2D prefill. Keeps individual Triton kernels well under Linux i915
# ccs0 preempt_timeout_ms (default 640 ms) / heartbeat_interval_ms (2500 ms)
# / dma_fence timeout (10 s) during 32k+ global attention prefill (Issue #13),
# while leaving short prompts and sliding-window layers (e.g. Gemma 4 window=512,
# head=256, chunk=1024 -> 134,217,728) completely unsplit.
DG2_DEFAULT_PREFILL_WORK_BUDGET = 128 * 1024 * 1024
DG2_MIN_PREFILL_CHUNK_Q = 32


# (min_head_dim_bucket -> (tile_size_prefill, num_warps, num_stages))
_DG2_PREFILL_TABLE: dict[int, tuple[int, int, int]] = {
    64: (32, 4, 1),
    128: (16, 4, 1),
    256: (16, 2, 1),
    512: (16, 2, 1),
}

# (head_size_padded -> (tile_size_decode, num_warps, num_stages))
_DG2_DECODE_2D_TABLE: dict[int, tuple[int, int, int]] = {
    64: (16, 4, 1),
    128: (16, 2, 1),
    256: (16, 2, 1),
    512: (16, 2, 1),
}

_DG2_DECODE_3D_TABLE: dict[int, tuple[int, int, int]] = {
    64: (16, 4, 1),
    128: (16, 2, 1),
    256: (16, 2, 1),
    512: (16, 2, 1),
}


def _next_power_of_2(value: int) -> int:
    v = max(1, int(value))
    return 1 << (v - 1).bit_length()


def _normalize_head_bucket(head_size_padded: int) -> int:
    if head_size_padded <= 64:
        return 64
    if head_size_padded <= 128:
        return 128
    if head_size_padded <= 256:
        return 256
    return 512


def estimate_triton_unified_attn_slm_bytes(
    head_size_padded: int,
    tile_size: int,
    element_size: int = 2,
    block_m: int = 16,
    num_stages: int = 1,
) -> int:
    """Estimate shared local memory (SLM) bytes for Triton ``kernel_unified_attention``.

    Models Triton's tile staging for Q (``block_m * head_size_padded``) plus
    K and V tiles (``2 * tile_size * head_size_padded * num_stages``).
    For example, Gemma 4 global attention (``head_size=512``, FP16):
    - Upstream default (``BLOCK_M=16``, ``TILE_SIZE=32``, ``stages=1``):
      ``(16 + 2 * 32) * 512 * 2 = 81,920`` bytes (> 65,536 B DG2 limit).
    - DG2 tuned (``BLOCK_M=16``, ``TILE_SIZE=16``, ``stages=1``):
      ``(16 + 2 * 16) * 512 * 2 = 49,152`` bytes (fits within 65,536 B).
    """
    stages = max(1, int(num_stages))
    q_bytes = int(block_m) * int(head_size_padded) * int(element_size)
    kv_bytes = 2 * int(tile_size) * int(head_size_padded) * int(element_size) * stages
    return q_bytes + kv_bytes


def get_dg2_triton_attn_config(
    head_size_padded: int,
    max_seqlen_q: int,
    is_3d: bool,
    element_size: int = 2,
    is_fp8_kv: bool = False,
    block_m_hint: int = 16,
) -> DG2TritonAttnConfig:
    """Return 128-GRF and 64 KiB SLM safe Triton unified_attention parameters for DG2.

    Args:
        head_size_padded: Power-of-two padded attention head dimension.
        max_seqlen_q: Maximum query sequence length in the batch.
        is_3d: Whether the kernel is launched in split-K 3D mode.
        element_size: Query element byte size (1 for FP8, 2 for FP16/BF16, 4 for FP32).
        is_fp8_kv: Whether KV cache uses FP8 storage (requires TILE_SIZE >= 32).
        block_m_hint: Query tile row count ``BLOCK_M`` used to check SLM budget.
    """
    bucket = _normalize_head_bucket(head_size_padded)
    is_decode = max_seqlen_q <= 1

    if not is_decode and not is_3d:
        tile_size, num_warps, num_stages = _DG2_PREFILL_TABLE[bucket]
        block_m: int | None = None
        if bucket >= 256 and max_seqlen_q >= 256:
            # Larger prefill batches with head_size>=256 keep BLOCK_M=16 and
            # warps=2 so GRF <= 128 and SLM <= 64 KiB without spilling.
            block_m = 16
        config = DG2TritonAttnConfig(
            tile_size=tile_size,
            num_warps=num_warps,
            num_stages=num_stages,
            block_m=block_m,
        )
    elif is_3d:
        tile_size, num_warps, num_stages = _DG2_DECODE_3D_TABLE[bucket]
        config = DG2TritonAttnConfig(
            tile_size=tile_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        tile_size, num_warps, num_stages = _DG2_DECODE_2D_TABLE[bucket]
        config = DG2TritonAttnConfig(
            tile_size=tile_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    # Triton FP8 dot path requires TILE_SIZE >= 32 on K/V dimension.
    min_tile = 32 if (element_size == 1 or is_fp8_kv) else 16
    tile = max(config.tile_size, min_tile)
    # Shrink tile toward min_tile if needed to fit within DG2's 64 KiB SLM limit.
    while (
        tile > min_tile
        and estimate_triton_unified_attn_slm_bytes(
            head_size_padded=head_size_padded,
            tile_size=tile,
            element_size=element_size,
            block_m=block_m_hint,
            num_stages=config.num_stages,
        )
        > DG2_MAX_SLM_BYTES
    ):
        tile = max(min_tile, tile // 2)

    if tile != config.tile_size:
        return DG2TritonAttnConfig(
            tile_size=tile,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            block_m=config.block_m,
        )
    return config


def validate_dg2_triton_attn_slm(
    head_size: int,
    element_size: int = 2,
    *,
    num_queries_per_kv: int = 1,
    is_fp8_kv: bool = False,
    max_slm_bytes: int = DG2_MAX_SLM_BYTES,
) -> tuple[bool, int, DG2TritonAttnConfig]:
    """Check whether DG2-tuned Triton unified attention fits within SLM limits.

    Returns ``(fits, required_slm_bytes, selected_config)``.
    """
    hs_padded = _next_power_of_2(head_size)
    block_m = 16 if num_queries_per_kv <= 16 else _next_power_of_2(num_queries_per_kv)
    cfg = get_dg2_triton_attn_config(
        head_size_padded=hs_padded,
        max_seqlen_q=64,
        is_3d=False,
        element_size=element_size,
        is_fp8_kv=is_fp8_kv,
        block_m_hint=block_m,
    )
    req_bytes = estimate_triton_unified_attn_slm_bytes(
        head_size_padded=hs_padded,
        tile_size=cfg.tile_size,
        element_size=element_size,
        block_m=block_m,
        num_stages=cfg.num_stages,
    )
    return req_bytes <= max_slm_bytes, req_bytes, cfg


def get_dg2_prefill_query_chunk_size(
    head_size_padded: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sliding_window: int = 0,
    *,
    block_q: int = 4,
    work_budget: int | None = None,
) -> int:
    """Compute a safe per-launch query chunk size for DG2 2D Triton prefill.

    Prevents single Triton prefill launches (e.g. Gemma 4 512-head global
    attention with ``max_seqlen_q=1024`` and ``max_seqlen_k=32256``) from
    monopolizing the DG2 compute streamer past Linux ``i915`` preemption,
    heartbeat, and DMA fence timeouts (Issue #13).

    Controlled by environment variables:
    - ``VLLM_A7X0_TRITON_PREFILL_CHUNK_Q``:
      ``0``/``off`` disables sub-chunking; positive int forces an explicit cap;
      ``auto`` (default) uses ``VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET``.
    - ``VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET``:
      Max ``max_seqlen_q * effective_k * head_size_padded`` per kernel launch
      (default ``134,217,728``).
    """
    q_len = int(max_seqlen_q)
    if q_len <= 1:
        return q_len

    bq = max(1, int(block_q))
    chunk_env = os.environ.get("VLLM_A7X0_TRITON_PREFILL_CHUNK_Q", "auto").strip().lower()
    if chunk_env in ("0", "off", "false", "no", "none", "disable"):
        return q_len
    if chunk_env and chunk_env != "auto":
        try:
            explicit = int(chunk_env)
        except ValueError:
            explicit = 0
        if explicit <= 0:
            return q_len
        aligned = max(bq, (explicit // bq) * bq)
        return min(q_len, aligned)

    effective_k = int(max_seqlen_k)
    if sliding_window > 0:
        effective_k = min(effective_k, int(sliding_window))
    if effective_k <= 0:
        return q_len

    if work_budget is None:
        raw_budget = os.environ.get("VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET", "").strip()
        if raw_budget:
            try:
                budget = int(raw_budget)
            except ValueError:
                budget = DG2_DEFAULT_PREFILL_WORK_BUDGET
        else:
            budget = DG2_DEFAULT_PREFILL_WORK_BUDGET
    else:
        budget = int(work_budget)

    if budget <= 0:
        return q_len

    hs = max(1, int(head_size_padded))
    if q_len * effective_k * hs <= budget:
        return q_len

    raw_q = budget // (effective_k * hs)
    min_q = max(bq, DG2_MIN_PREFILL_CHUNK_Q)
    if raw_q <= min_q:
        aligned = ((min_q + bq - 1) // bq) * bq
    else:
        aligned = max(min_q, (raw_q // bq) * bq)
    return min(q_len, aligned)


def should_sync_dg2_prefill_chunk() -> bool:
    """Whether to drain the XPU queue between DG2 long-prefill query sub-chunks."""
    raw = os.environ.get("VLLM_A7X0_PREFILL_SYNC_PER_CHUNK", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _slice_seq_scale(tensor: Any, seq_idx: int, num_seqs: int) -> Any:
    if tensor is None:
        return None
    shape = getattr(tensor, "shape", None)
    if shape is not None and len(shape) >= 1 and shape[0] == num_seqs:
        return tensor[seq_idx : seq_idx + 1]
    return tensor


def maybe_run_dg2_chunked_unified_attention(
    unified_attn_fn: Callable[..., Any],
    *,
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    cu_seqlens_q: Any,
    max_seqlen_q: int,
    seqused_k: Any,
    max_seqlen_k: int,
    window_size: tuple[int, int],
    block_table: Any,
    causal: Any,
    q_descale: Any,
    k_descale: Any,
    v_descale: Any,
    qq_bias: Any = None,
    mm_prefix_range: Any = None,
    rswa_prefix_lens: Any = None,
    rswa_window: int | None = None,
    chunk_lookback: int = -1,
    extra_kwargs: dict[str, Any] | None = None,
) -> bool:
    """Split oversized DG2 causal 2D prefill calls into bounded query sub-chunks.

    Returns ``True`` if this helper executed the attention call in sub-chunks
    (writing directly into ``out``), or ``False`` if the caller should proceed
    with its normal single-launch path.
    """
    import torch

    if max_seqlen_q <= 1:
        return False
    tensor_cls = getattr(torch, "Tensor", None)
    if (tensor_cls is not None and isinstance(causal, tensor_cls)) or hasattr(
        causal, "shape"
    ):
        return False
    if not bool(causal):
        return False
    if (
        mm_prefix_range is not None
        or (rswa_window is not None and rswa_prefix_lens is not None)
        or qq_bias is not None
        or chunk_lookback >= 0
    ):
        return False

    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(is_compiling) and is_compiling():
        return False

    num_seqs = len(seqused_k)
    if num_seqs <= 0:
        return False

    num_query_heads = int(q.shape[1])
    num_kv_heads = int(k.shape[2])
    num_queries_per_kv = max(1, num_query_heads // max(1, num_kv_heads))
    head_size_padded = _next_power_of_2(int(q.shape[2]))
    block_m = 16 if num_queries_per_kv <= 16 else _next_power_of_2(num_queries_per_kv)
    block_q = max(1, block_m // num_queries_per_kv)
    sliding_window_val = 1 + int(window_size[0]) if int(window_size[0]) >= 0 else 0

    sub_q = get_dg2_prefill_query_chunk_size(
        head_size_padded=head_size_padded,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        sliding_window=sliding_window_val,
        block_q=block_q,
    )
    if sub_q >= max_seqlen_q:
        return False

    sync_chunks = should_sync_dg2_prefill_chunk()
    xpu_mod = getattr(torch, "xpu", None)
    xpu_sync = getattr(xpu_mod, "synchronize", None) if xpu_mod is not None else None
    q_dev = getattr(q, "device", None)
    can_sync_xpu = (
        sync_chunks
        and callable(xpu_sync)
        and getattr(q_dev, "type", "") == "xpu"
    )

    fwd_kwargs = dict(extra_kwargs or {})
    # Sub-chunks run uniformly in 2D mode so tail chunks never mismatch 3D scratch.
    fwd_kwargs["seq_threshold_3D"] = None
    fwd_kwargs["window_size"] = window_size
    fwd_kwargs["causal"] = causal
    fwd_kwargs["qq_bias"] = qq_bias
    fwd_kwargs["mm_prefix_range"] = mm_prefix_range
    fwd_kwargs["rswa_prefix_lens"] = rswa_prefix_lens
    fwd_kwargs["rswa_window"] = rswa_window
    fwd_kwargs["chunk_lookback"] = chunk_lookback

    # Fast path for single-sequence prefill: avoids any D2H .tolist() sync.
    if num_seqs == 1 and int(q.shape[0]) == int(max_seqlen_q):
        q_total = int(max_seqlen_q)
        for start in range(0, q_total, sub_q):
            end = min(q_total, start + sub_q)
            cur_len = end - start
            trailing = q_total - end
            sub_cu_q = torch.tensor(
                [0, cur_len], dtype=cu_seqlens_q.dtype, device=cu_seqlens_q.device
            )
            sub_seq_k = seqused_k if trailing == 0 else (seqused_k - trailing)
            sub_max_k = max(cur_len, int(max_seqlen_k) - trailing)
            unified_attn_fn(
                q=q[start:end],
                k=k,
                v=v,
                out=out[start:end],
                cu_seqlens_q=sub_cu_q,
                max_seqlen_q=cur_len,
                seqused_k=sub_seq_k,
                max_seqlen_k=sub_max_k,
                block_table=block_table,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                **fwd_kwargs,
            )
            if can_sync_xpu:
                xpu_sync()
        return True

    # General multi-sequence path (e.g. mixed chunked prefill + concurrent decode).
    cu_list = [int(x) for x in cu_seqlens_q.tolist()]
    sk_list = [int(x) for x in seqused_k.tolist()]
    for seq_idx in range(num_seqs):
        s0 = cu_list[seq_idx]
        s1 = cu_list[seq_idx + 1]
        q_len_i = s1 - s0
        if q_len_i <= 0:
            continue
        seq_k_i = sk_list[seq_idx]
        sub_q_i = get_dg2_prefill_query_chunk_size(
            head_size_padded=head_size_padded,
            max_seqlen_q=q_len_i,
            max_seqlen_k=seq_k_i,
            sliding_window=sliding_window_val,
            block_q=block_q,
        )
        bt_i = block_table[seq_idx : seq_idx + 1]
        qd_i = _slice_seq_scale(q_descale, seq_idx, num_seqs)
        kd_i = _slice_seq_scale(k_descale, seq_idx, num_seqs)
        vd_i = _slice_seq_scale(v_descale, seq_idx, num_seqs)

        for off in range(0, q_len_i, sub_q_i):
            end_off = min(q_len_i, off + sub_q_i)
            cur_len = end_off - off
            trailing = q_len_i - end_off
            cur_k = max(cur_len, seq_k_i - trailing)
            sub_cu_q = torch.tensor(
                [0, cur_len], dtype=cu_seqlens_q.dtype, device=cu_seqlens_q.device
            )
            sub_seq_k = torch.tensor(
                [cur_k], dtype=seqused_k.dtype, device=seqused_k.device
            )
            unified_attn_fn(
                q=q[s0 + off : s0 + end_off],
                k=k,
                v=v,
                out=out[s0 + off : s0 + end_off],
                cu_seqlens_q=sub_cu_q,
                max_seqlen_q=cur_len,
                seqused_k=sub_seq_k,
                max_seqlen_k=cur_k,
                block_table=bt_i,
                q_descale=qd_i,
                k_descale=kd_i,
                v_descale=vd_i,
                **fwd_kwargs,
            )
            if can_sync_xpu and (q_len_i > sub_q_i or cur_k >= 4096):
                xpu_sync()
    return True


def estimate_dg2_active_workgroups_per_xe_core(
    num_seqs: int,
    num_kv_heads: int,
    xe_cores: int = 32,
) -> float:
    """Estimate wave occupancy across A750 (28) or A770 (32) Xe-cores."""
    cores = max(1, xe_cores)
    return (num_seqs * num_kv_heads) / float(cores)
