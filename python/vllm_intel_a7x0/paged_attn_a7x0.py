# SPDX-License-Identifier: Apache-2.0
"""PagedAttention decode routing for Intel Arc A7X0 (DG2/Xe-HPG).

Upstream vLLM on XPU forces NHD KV cache layout and routes through
TRITON_ATTN (`unified_attention`). This module provides an opt-in
(`VLLM_A7X0_USE_CUSTOM_ATTN=1`) fast decode router targeting our native
SYCL SIMD16 Split-K kernel (`torch.ops._a7x0_C.paged_attn_decode`) while
safely falling back to 128-GRF tuned Triton Unified Attention for prefill,
FP8/INT4 KV caches, ALiBi, sinks, or multi-token speculative decode.
"""

from __future__ import annotations

import math
import os
from typing import Any


def is_custom_paged_attn_enabled() -> bool:
    """Check if opt-in native SYCL decode PagedAttention is requested."""
    return os.environ.get("VLLM_A7X0_USE_CUSTOM_ATTN", "0") == "1"


def _get_a7x0_paged_attn_op() -> Any | None:
    try:
        import torch

        ns = getattr(torch.ops, "_a7x0_C", None)
        if ns is None:
            return None
        return getattr(ns, "paged_attn_decode", None)
    except Exception:
        return None


def should_use_custom_paged_attn(
    query: Any,
    key_cache: Any,
    max_seqlen_q: int,
    use_alibi: bool = False,
    use_sinks: bool = False,
    kv_quant_enabled: bool = False,
    use_rswa: bool = False,
    use_mm_prefix: bool = False,
    use_qq_bias: bool = False,
    use_per_seq_causal: bool = False,
    output_scale: Any | None = None,
) -> bool:
    """Determine if a batch qualifies for `_a7x0_C.paged_attn_decode`."""
    if not is_custom_paged_attn_enabled():
        return False

    if _get_a7x0_paged_attn_op() is None:
        return False

    if max_seqlen_q != 1:
        return False

    if (
        use_alibi
        or use_sinks
        or kv_quant_enabled
        or use_rswa
        or use_mm_prefix
        or use_qq_bias
        or use_per_seq_causal
        or output_scale is not None
    ):
        return False

    if getattr(query, "ndim", 0) != 3 or getattr(key_cache, "ndim", 0) != 4:
        return False

    if int(query.shape[2]) > 256:
        return False

    try:
        import torch

        fp16 = getattr(torch, "float16", None)
        if fp16 is None:
            return False
        if query.dtype != fp16 or key_cache.dtype != fp16:
            return False
    except Exception:
        return False

    return True


def a7x0_paged_attn_decode(
    query: Any,
    key_cache: Any,
    value_cache: Any,
    block_table: Any,
    seq_lens: Any,
    output: Any,
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    sliding_window: int = -1,
) -> Any:
    """Invoke `torch.ops._a7x0_C.paged_attn_decode` on NHD KV cache."""
    op = _get_a7x0_paged_attn_op()
    if op is None:
        raise RuntimeError(
            "vllm_intel_a7x0 native extension `_a7x0_C.paged_attn_decode` "
            "is not built or loaded."
        )

    head_size = int(query.shape[2])
    scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else 1.0 / math.sqrt(head_size)
    )
    return op(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        output,
        scale,
        float(softcap) if softcap is not None else 0.0,
        int(sliding_window),
    )


def has_native_paged_attn_kernel() -> bool:
    """Return True if `_a7x0_C.paged_attn_decode` is available."""
    return _get_a7x0_paged_attn_op() is not None


try:
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
        TritonAttentionMetadata,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    class A7X0AttentionImpl(TritonAttentionImpl):
        """Hybrid PagedAttention impl for Arc A7X0 (DG2/Xe-HPG).

        Routes pure FP16 decode steps (`max_query_len == 1`, non-quantized,
        no ALiBi/sinks/R-SWA) to native `_a7x0_C.paged_attn_decode` when opted in
        via `VLLM_A7X0_USE_CUSTOM_ATTN=1`; delegates prefill and complex attention
        features to DG2-tuned 128-GRF Triton Unified Attention.
        """

        def forward(
            self,
            layer: Any,
            query: Any,
            key: Any,
            value: Any,
            kv_cache: Any,
            attn_metadata: TritonAttentionMetadata,
            output: Any,
            output_scale: Any | None = None,
            output_block_scale: Any | None = None,
        ) -> Any:
            if (
                attn_metadata is not None
                and output_block_scale is None
                and self.attn_type == AttentionType.DECODER
                and getattr(self, "_kv_quant_mode", KVQuantMode.NONE)
                == KVQuantMode.NONE
                and attn_metadata.max_query_len == 1
                and attn_metadata.rswa_window is None
                and attn_metadata.mm_prefix_range_tensor is None
                and self.chunk_lookback < 0
                and isinstance(attn_metadata.causal, bool)
                and attn_metadata.causal
            ):
                num_actual_tokens = attn_metadata.num_actual_tokens
                num_seqs = int(attn_metadata.seq_lens.shape[0])
                if num_actual_tokens == num_seqs:
                    if (
                        getattr(self, "head_size_v", self.head_size) == self.head_size
                        and kv_cache.shape[-1] == 2 * self.head_size
                    ):
                        kv_t = kv_cache.transpose(1, 2)
                        key_cache, value_cache = kv_t.split(self.head_size, dim=-1)
                    else:
                        return super().forward(
                            layer,
                            query,
                            key,
                            value,
                            kv_cache,
                            attn_metadata,
                            output,
                            output_scale=output_scale,
                            output_block_scale=output_block_scale,
                        )
                    q_slice = query[:num_actual_tokens]
                    out_slice = output[:num_actual_tokens]
                    if should_use_custom_paged_attn(
                        q_slice,
                        key_cache,
                        max_seqlen_q=attn_metadata.max_query_len,
                        use_alibi=(self.alibi_slopes is not None),
                        use_sinks=(self.sinks is not None),
                        kv_quant_enabled=False,
                        use_rswa=(attn_metadata.rswa_window is not None),
                        use_mm_prefix=(
                            attn_metadata.mm_prefix_range_tensor is not None
                        ),
                        output_scale=output_scale,
                    ):
                        sw_val = (
                            1 + self.sliding_window[0]
                            if self.sliding_window[0] >= 0
                            else -1
                        )
                        a7x0_paged_attn_decode(
                            q_slice,
                            key_cache,
                            value_cache,
                            attn_metadata.block_table,
                            attn_metadata.seq_lens,
                            out_slice,
                            softmax_scale=self.scale,
                            softcap=self.logits_soft_cap,
                            sliding_window=sw_val,
                        )
                        return output

            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )

    class A7X0AttentionBackend(TritonAttentionBackend):
        """AttentionBackend using A7X0AttentionImpl (NHD layout, DG2 decode)."""

        @staticmethod
        def get_name() -> str:
            # Keep TRITON_ATTN identifier so upstream Attention.__init__
            # invariants (e.g. chunk_lookback > -1) pass while routing via
            # A7X0AttentionImpl.
            return "TRITON_ATTN"

        @staticmethod
        def get_impl_cls() -> type[A7X0AttentionImpl]:
            return A7X0AttentionImpl

except Exception:  # pragma: no cover - lightweight unit test mocks omit v1 attn
    A7X0AttentionImpl = None  # type: ignore[misc,assignment]
    A7X0AttentionBackend = None  # type: ignore[misc,assignment]


def get_a7x0_attention_backend_path() -> str | None:
    """Return dotted class path for `A7X0AttentionBackend` when usable."""
    if A7X0AttentionBackend is None or not has_native_paged_attn_kernel():
        return None
    return "vllm_intel_a7x0.paged_attn_a7x0.A7X0AttentionBackend"
