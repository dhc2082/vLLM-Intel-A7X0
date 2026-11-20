// SPDX-License-Identifier: Apache-2.0
// PyTorch ATen wrappers for Intel Arc A7X0 ESIMD SwiGLU & Rotary Embedding ops.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <cstdint>
#include <optional>

namespace vllm_a7x0 {

void launch_esimd_silu_and_mul_fp16(
    const void* input_ptr,
    void* output_ptr,
    int64_t rows,
    int64_t hidden_d,
    int64_t device_index);

void launch_esimd_rotary_embedding_fp16(
    const int64_t* positions_ptr,
    void* query_ptr,
    void* key_ptr,
    const void* cos_sin_cache_ptr,
    int64_t num_tokens,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t rotary_dim,
    int64_t max_pos,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    bool is_neox_style,
    int64_t device_index);

namespace {

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

}  // namespace

at::Tensor op_esimd_silu_and_mul(
    const at::Tensor& input,
    at::Tensor& output) {
    TORCH_CHECK(input.is_xpu(), "input must reside on XPU");
    TORCH_CHECK(output.is_xpu(), "output must reside on XPU");
    const auto dev = input.device();
    TORCH_CHECK(
        output.device() == dev,
        "input and output must be on the same XPU device");
    TORCH_CHECK(
        input.scalar_type() == at::ScalarType::Half &&
            output.scalar_type() == at::ScalarType::Half,
        "A7X0 ESIMD silu_and_mul expects float16 tensors");
    TORCH_CHECK(input.dim() >= 1, "input must have rank >= 1");
    TORCH_CHECK(
        output.dim() == input.dim(),
        "output rank must match input rank");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    TORCH_CHECK(
        input.size(-1) % 2 == 0,
        "input last dimension must be even (2 * hidden_d)");

    const int64_t hidden_d = input.size(-1) / 2;
    TORCH_CHECK(output.size(-1) == hidden_d, "output last dim mismatch");
    for (int64_t i = 0; i + 1 < input.dim(); ++i) {
        TORCH_CHECK(
            input.size(i) == output.size(i),
            "input and output leading dimension sizes must match");
    }

    if (hidden_d == 0 || input.numel() == 0) {
        return output;
    }

    TORCH_CHECK(
        hidden_d % 8 == 0,
        "hidden_d must be divisible by 8 for 16B ESIMD block IO");
    TORCH_CHECK(
        is_16b_aligned(input.data_ptr()) && is_16b_aligned(output.data_ptr()),
        "input and output must be 16-byte aligned");

    const int64_t rows = output.numel() / hidden_d;
    const at::DeviceGuard device_guard(dev);
    launch_esimd_silu_and_mul_fp16(
        input.data_ptr(),
        output.data_ptr(),
        rows,
        hidden_d,
        dev.index());
    return output;
}

void op_esimd_rotary_embedding(
    const at::Tensor& positions,
    at::Tensor& query,
    const std::optional<at::Tensor>& key,
    int64_t head_size,
    const at::Tensor& cos_sin_cache,
    bool is_neox_style) {
    TORCH_CHECK(positions.is_xpu(), "positions must reside on XPU");
    TORCH_CHECK(query.is_xpu(), "query must reside on XPU");
    TORCH_CHECK(cos_sin_cache.is_xpu(), "cos_sin_cache must reside on XPU");

    const auto dev = query.device();
    TORCH_CHECK(
        positions.device() == dev && cos_sin_cache.device() == dev,
        "positions, query, and cos_sin_cache must reside on the same XPU device");
    TORCH_CHECK(
        query.scalar_type() == at::ScalarType::Half &&
            cos_sin_cache.scalar_type() == at::ScalarType::Half,
        "A7X0 ESIMD rotary_embedding expects float16 query and cos_sin_cache");
    TORCH_CHECK(head_size > 0, "head_size must be positive");
    TORCH_CHECK(
        cos_sin_cache.dim() == 2 && cos_sin_cache.is_contiguous(),
        "cos_sin_cache must be contiguous 2D [max_pos, rotary_dim]");
    const int64_t max_pos = cos_sin_cache.size(0);
    const int64_t rotary_dim = cos_sin_cache.size(1);
    TORCH_CHECK(
        rotary_dim >= 16 && rotary_dim <= head_size && (rotary_dim % 16 == 0) &&
            rotary_dim <= 256,
        "rotary_dim must be a multiple of 16 in [16, min(head_size, 256)]");
    TORCH_CHECK(
        is_16b_aligned(cos_sin_cache.data_ptr()),
        "cos_sin_cache must be 16-byte aligned");

    TORCH_CHECK(
        query.dim() == 2 || query.dim() == 3,
        "query must be 2D [tokens, heads*hs] or 3D [tokens, heads, hs]");
    const int64_t num_tokens = query.size(0);
    TORCH_CHECK(
        positions.dim() == 1 && positions.size(0) == num_tokens,
        "positions must be 1D [tokens] matching query token count");
    TORCH_CHECK(
        query.stride(-1) == 1,
        "query inner dimension must be contiguous");
    TORCH_CHECK(is_16b_aligned(query.data_ptr()), "query must be 16-byte aligned");

    int64_t num_q_heads = 0;
    const int64_t q_stride0 = query.stride(0);
    int64_t q_stride1 = head_size;
    if (query.dim() == 2) {
        TORCH_CHECK(query.size(1) % head_size == 0, "query dim1 must divide head_size");
        num_q_heads = query.size(1) / head_size;
    } else {
        TORCH_CHECK(query.size(2) == head_size, "query dim2 must match head_size");
        num_q_heads = query.size(1);
        q_stride1 = query.stride(1);
    }
    TORCH_CHECK(
        (num_tokens <= 1 || q_stride0 % 8 == 0) &&
            (num_q_heads <= 1 || q_stride1 % 8 == 0),
        "query strides must be divisible by 8 for 16B ESIMD block IO");

    void* key_ptr = nullptr;
    int64_t num_kv_heads = 0;
    int64_t k_stride0 = 0;
    int64_t k_stride1 = head_size;
    if (key.has_value()) {
        const at::Tensor& k_t = *key;
        TORCH_CHECK(
            k_t.is_xpu() && k_t.device() == dev &&
                k_t.scalar_type() == at::ScalarType::Half,
            "key must be float16 on same XPU device as query");
        TORCH_CHECK(
            (k_t.dim() == 2 || k_t.dim() == 3) && k_t.size(0) == num_tokens,
            "key token count and rank must match query");
        TORCH_CHECK(k_t.stride(-1) == 1, "key inner dimension must be contiguous");
        TORCH_CHECK(is_16b_aligned(k_t.data_ptr()), "key must be 16-byte aligned");
        k_stride0 = k_t.stride(0);
        if (k_t.dim() == 2) {
            TORCH_CHECK(k_t.size(1) % head_size == 0, "key dim1 must divide head_size");
            num_kv_heads = k_t.size(1) / head_size;
        } else {
            TORCH_CHECK(k_t.size(2) == head_size, "key dim2 must match head_size");
            num_kv_heads = k_t.size(1);
            k_stride1 = k_t.stride(1);
        }
        TORCH_CHECK(
            (num_tokens <= 1 || k_stride0 % 8 == 0) &&
                (num_kv_heads <= 1 || k_stride1 % 8 == 0),
            "key strides must be divisible by 8 for 16B ESIMD block IO");
        key_ptr = k_t.data_ptr();
    }

    if (num_tokens == 0 || max_pos == 0) {
        return;
    }

    const at::DeviceGuard device_guard(dev);
    at::Tensor pos_i64 =
        (positions.scalar_type() == at::ScalarType::Long && positions.is_contiguous())
            ? positions
            : positions.to(at::ScalarType::Long).contiguous();

    launch_esimd_rotary_embedding_fp16(
        pos_i64.data_ptr<int64_t>(),
        query.data_ptr(),
        key_ptr,
        cos_sin_cache.data_ptr(),
        num_tokens,
        num_q_heads,
        num_kv_heads,
        rotary_dim,
        max_pos,
        q_stride0,
        q_stride1,
        k_stride0,
        k_stride1,
        is_neox_style,
        dev.index());
}

}  // namespace vllm_a7x0
