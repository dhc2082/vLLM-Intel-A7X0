// SPDX-License-Identifier: Apache-2.0
// PyTorch ATen wrapper for Intel Arc A7X0 SYCL decode PagedAttention.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <cstdint>

namespace vllm_a7x0 {

void launch_sycl_paged_attn_decode_fp16(
    const void* query_ptr,
    const void* key_cache_ptr,
    const void* value_cache_ptr,
    const int32_t* block_table_ptr,
    const int32_t* seq_lens_ptr,
    void* output_ptr,
    int64_t num_seqs,
    int64_t num_query_heads,
    int64_t num_kv_heads,
    int64_t head_size,
    int64_t block_size,
    int64_t num_blocks,
    int64_t max_num_blocks_per_seq,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t q_stride2,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t k_stride3,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2,
    int64_t v_stride3,
    int64_t out_stride0,
    int64_t out_stride1,
    int64_t out_stride2,
    int64_t block_table_stride0,
    double scale,
    double softcap,
    int64_t sliding_window,
    int64_t device_index);

at::Tensor op_paged_attn_decode(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& output,
    double scale,
    double softcap,
    int64_t sliding_window) {
    TORCH_CHECK(query.is_xpu(), "query must reside on XPU");
    TORCH_CHECK(key_cache.is_xpu(), "key_cache must reside on XPU");
    TORCH_CHECK(value_cache.is_xpu(), "value_cache must reside on XPU");
    TORCH_CHECK(block_table.is_xpu(), "block_table must reside on XPU");
    TORCH_CHECK(seq_lens.is_xpu(), "seq_lens must reside on XPU");
    TORCH_CHECK(output.is_xpu(), "output must reside on XPU");

    const auto dev = query.device();
    TORCH_CHECK(
        key_cache.device() == dev && value_cache.device() == dev &&
            block_table.device() == dev && seq_lens.device() == dev &&
            output.device() == dev,
        "All paged_attn_decode tensors must reside on the same XPU device");

    TORCH_CHECK(
        query.scalar_type() == at::ScalarType::Half &&
            key_cache.scalar_type() == at::ScalarType::Half &&
            value_cache.scalar_type() == at::ScalarType::Half &&
            output.scalar_type() == at::ScalarType::Half,
        "A7X0 paged_attn_decode supports float16 query/kv/output");

    TORCH_CHECK(query.dim() == 3, "query must be [num_seqs, num_query_heads, head_size]");
    TORCH_CHECK(
        key_cache.dim() == 4 && value_cache.dim() == 4,
        "key_cache and value_cache must be 4D NHD tensors");
    TORCH_CHECK(
        key_cache.sizes() == value_cache.sizes(),
        "key_cache and value_cache shapes must match");
    TORCH_CHECK(
        output.sizes() == query.sizes(),
        "output shape must match query shape");
    TORCH_CHECK(block_table.dim() == 2, "block_table must be 2D [num_seqs, max_blocks]");
    TORCH_CHECK(seq_lens.dim() == 1, "seq_lens must be 1D [num_seqs]");

    const int64_t num_seqs = query.size(0);
    const int64_t num_query_heads = query.size(1);
    const int64_t head_size = query.size(2);
    const int64_t num_blocks = key_cache.size(0);
    const int64_t block_size = key_cache.size(1);
    const int64_t num_kv_heads = key_cache.size(2);
    const int64_t max_num_blocks_per_seq = block_table.size(1);

    TORCH_CHECK(
        head_size > 0 && head_size <= 256,
        "A7X0 paged_attn_decode supports 1 <= head_size <= 256");
    TORCH_CHECK(block_size > 0, "KV cache block_size must be positive");
    TORCH_CHECK(max_num_blocks_per_seq >= 0, "max_num_blocks_per_seq must be >= 0");
    TORCH_CHECK(
        key_cache.size(3) == head_size,
        "KV cache head_size does not match query head_size");
    TORCH_CHECK(
        num_kv_heads > 0 && (num_query_heads % num_kv_heads == 0),
        "num_query_heads must be a positive multiple of num_kv_heads");
    TORCH_CHECK(
        block_table.size(0) >= num_seqs && seq_lens.size(0) >= num_seqs,
        "block_table and seq_lens first dimension must cover num_seqs");

    if (num_seqs == 0) {
        return output;
    }

    const at::DeviceGuard device_guard(dev);
    at::Tensor bt_i32 =
        (block_table.scalar_type() == at::ScalarType::Int &&
         block_table.stride(1) == 1)
            ? block_table
            : block_table.to(at::ScalarType::Int).contiguous();
    at::Tensor sl_i32 =
        (seq_lens.scalar_type() == at::ScalarType::Int && seq_lens.is_contiguous())
            ? seq_lens
            : seq_lens.to(at::ScalarType::Int).contiguous();

    launch_sycl_paged_attn_decode_fp16(
        query.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        bt_i32.data_ptr<int32_t>(),
        sl_i32.data_ptr<int32_t>(),
        output.data_ptr(),
        num_seqs,
        num_query_heads,
        num_kv_heads,
        head_size,
        block_size,
        num_blocks,
        max_num_blocks_per_seq,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        bt_i32.stride(0),
        scale,
        softcap,
        sliding_window,
        dev.index());

    return output;
}

}  // namespace vllm_a7x0
