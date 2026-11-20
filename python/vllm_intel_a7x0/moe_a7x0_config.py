# SPDX-License-Identifier: Apache-2.0
"""DG2 (Xe-HPG) 128-GRF Triton FusedMoE configuration helper for Arc A7X0.

Upstream vLLM's `fused_moe.get_default_config` assumes CUDA/PVC-class register
files and software pipelining (`num_stages = 3` or `4`, `BLOCK_SIZE_N = 128`,
`num_warps = 8`), which causes `OutOfResources` or severe local-memory register
spills on 128-GRF Alchemist ACM-G10 GPUs (A770 32 Xe-cores / A750 28 Xe-cores).
"""

from __future__ import annotations

from typing import Sequence


def get_dg2_fused_moe_config(
    m: int,
    num_experts: int,
    n: int,
    k: int,
    topk: int,
    dtype: str | None,
    block_shape: Sequence[int] | None = None,
) -> dict[str, int]:
    """Return a 128-GRF safe Triton FusedMoE kernel configuration for Arc A7X0."""
    tokens_per_expert = m // max(num_experts, 1)

    if dtype == "fp8_w8a8" and block_shape is not None:
        block_n = min(64, int(block_shape[0])) if int(block_shape[0]) % 64 == 0 else int(block_shape[0])
        return {
            "BLOCK_SIZE_M": 16 if m <= 64 else 32,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": int(block_shape[1]),
            "GROUP_SIZE_M": 1 if m <= 32 else 8,
            "SPLIT_K": 1,
            "num_warps": 4,
            "num_stages": 1,
        }

    if dtype in ("int4_w4a16", "int8_w8a16") and block_shape is not None:
        if m <= 20:
            block_m = 16
        elif m <= 40:
            block_m = 32
        else:
            block_m = 64
        return {
            "BLOCK_SIZE_M": block_m,
            "GROUP_SIZE_M": 1,
            "SPLIT_K": 1,
            "num_warps": 4,
            "num_stages": 1,
        }

    if m <= 32:
        block_m = 16
    elif m <= 128:
        block_m = 32
    else:
        block_m = 64

    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 4 if tokens_per_expert > 64 else 1,
        "SPLIT_K": 1,
        "num_warps": 4,
        "num_stages": 1,
    }
