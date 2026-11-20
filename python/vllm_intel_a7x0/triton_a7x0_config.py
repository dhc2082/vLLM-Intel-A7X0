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


@dataclass(frozen=True)
class DG2TritonAttnConfig:
    """Launch parameters for Triton unified_attention on DG2 128-GRF GPUs."""

    tile_size: int
    num_warps: int
    num_stages: int
    block_m: int | None = None


# Intel Arc A770 / A750 (ACM-G10 / DG2 / Xe-HPG) workgroup SLM limit: 64 KiB
DG2_MAX_SLM_BYTES = 65536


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


def estimate_dg2_active_workgroups_per_xe_core(
    num_seqs: int,
    num_kv_heads: int,
    xe_cores: int = 32,
) -> float:
    """Estimate wave occupancy across A750 (28) or A770 (32) Xe-cores."""
    cores = max(1, xe_cores)
    return (num_seqs * num_kv_heads) / float(cores)
