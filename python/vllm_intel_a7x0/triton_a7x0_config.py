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


# (min_head_dim_bucket -> (tile_size_prefill, num_warps, num_stages))
_DG2_PREFILL_TABLE: dict[int, tuple[int, int, int]] = {
    64: (32, 4, 1),
    128: (16, 4, 1),
    256: (16, 2, 1),
}

# (head_size_padded -> (tile_size_decode, num_warps, num_stages))
_DG2_DECODE_2D_TABLE: dict[int, tuple[int, int, int]] = {
    64: (16, 4, 1),
    128: (16, 2, 1),
    256: (16, 2, 1),
}

_DG2_DECODE_3D_TABLE: dict[int, tuple[int, int, int]] = {
    64: (16, 4, 1),
    128: (16, 2, 1),
    256: (16, 2, 1),
}


def _normalize_head_bucket(head_size_padded: int) -> int:
    if head_size_padded <= 64:
        return 64
    if head_size_padded <= 128:
        return 128
    return 256


def get_dg2_triton_attn_config(
    head_size_padded: int,
    max_seqlen_q: int,
    is_3d: bool,
    element_size: int = 2,
    is_fp8_kv: bool = False,
) -> DG2TritonAttnConfig:
    """Return 128-GRF safe Triton unified_attention launch parameters for DG2.

    Args:
        head_size_padded: Power-of-two padded attention head dimension.
        max_seqlen_q: Maximum query sequence length in the batch.
        is_3d: Whether the kernel is launched in split-K 3D mode.
        element_size: Query element byte size (1 for FP8, 2 for FP16/BF16).
        is_fp8_kv: Whether KV cache uses FP8 storage (requires TILE_SIZE >= 32).
    """
    bucket = _normalize_head_bucket(head_size_padded)
    is_decode = max_seqlen_q <= 1

    if not is_decode and not is_3d:
        tile_size, num_warps, num_stages = _DG2_PREFILL_TABLE[bucket]
        block_m: int | None = None
        if bucket >= 256 and max_seqlen_q >= 256:
            # Larger prefill batches with head_size=256 benefit from smaller
            # BLOCK_M=16 already, keeping warps=2 so GRF <= 128 without spill.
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
    min_tile = 32 if (element_size == 1 or is_fp8_kv) else config.tile_size
    if config.tile_size < min_tile:
        return DG2TritonAttnConfig(
            tile_size=min_tile,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            block_m=config.block_m,
        )
    return config


def estimate_dg2_active_workgroups_per_xe_core(
    num_seqs: int,
    num_kv_heads: int,
    xe_cores: int = 32,
) -> float:
    """Estimate wave occupancy across A750 (28) or A770 (32) Xe-cores."""
    cores = max(1, xe_cores)
    return (num_seqs * num_kv_heads) / float(cores)
