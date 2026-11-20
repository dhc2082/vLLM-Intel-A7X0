// SPDX-License-Identifier: Apache-2.0
// PyTorch ATen wrappers for Intel Arc A7X0 ESIMD Fused Add-RMSNorm & RMSNorm.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <cstdint>
#include <optional>

namespace vllm_a7x0 {

void launch_esimd_fused_add_rmsnorm_fp16(
    void* hidden_ptr,
    void* residual_ptr,
    const void* weight_ptr,
    int64_t rows,
    int64_t hidden_size,
    double eps,
    int64_t device_index);

void launch_esimd_rmsnorm_fp16(
    const void* input_ptr,
    const void* weight_ptr,
    void* output_ptr,
    int64_t rows,
    int64_t hidden_size,
    double eps,
    int64_t device_index);

namespace {

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

}  // namespace

at::Tensor op_esimd_fused_add_rmsnorm(
    at::Tensor& hidden_states,
    at::Tensor& residual,
    const std::optional<at::Tensor>& weight,
    double eps) {
    TORCH_CHECK(hidden_states.is_xpu(), "hidden_states must reside on XPU");
    TORCH_CHECK(residual.is_xpu(), "residual must reside on XPU");
    const auto dev = hidden_states.device();
    TORCH_CHECK(
        residual.device() == dev,
        "hidden_states and residual must be on the same XPU device");
    TORCH_CHECK(
        hidden_states.scalar_type() == at::ScalarType::Half,
        "A7X0 ESIMD fused_add_rmsnorm expects float16 hidden_states");
    TORCH_CHECK(
        residual.scalar_type() == at::ScalarType::Half,
        "A7X0 ESIMD fused_add_rmsnorm expects float16 residual");
    TORCH_CHECK(
        hidden_states.sizes() == residual.sizes(),
        "hidden_states and residual must have identical shape");
    TORCH_CHECK(hidden_states.dim() >= 1, "hidden_states must be at least 1D");
    TORCH_CHECK(hidden_states.is_contiguous(), "hidden_states must be contiguous");
    TORCH_CHECK(residual.is_contiguous(), "residual must be contiguous");

    const int64_t hidden_size = hidden_states.size(-1);
    TORCH_CHECK(
        hidden_size >= 16 && (hidden_size % 8 == 0),
        "hidden_size must be >= 16 and divisible by 8 for 16B ESIMD block IO");
    if (hidden_states.numel() == 0) {
        return hidden_states;
    }

    TORCH_CHECK(
        is_16b_aligned(hidden_states.data_ptr()) &&
            is_16b_aligned(residual.data_ptr()),
        "hidden_states and residual must be 16-byte aligned");

    const int64_t rows = hidden_states.numel() / hidden_size;

    const void* weight_ptr = nullptr;
    if (weight.has_value()) {
        const at::Tensor& w = *weight;
        TORCH_CHECK(w.is_xpu(), "weight must reside on XPU");
        TORCH_CHECK(
            w.device() == dev,
            "weight must be on the same XPU device");
        TORCH_CHECK(
            w.scalar_type() == at::ScalarType::Half,
            "weight must be float16");
        TORCH_CHECK(
            w.dim() == 1 && w.size(0) == hidden_size,
            "weight shape must match hidden_size");
        TORCH_CHECK(w.is_contiguous(), "weight must be contiguous");
        TORCH_CHECK(is_16b_aligned(w.data_ptr()), "weight must be 16-byte aligned");
        weight_ptr = w.data_ptr();
    }

    const at::DeviceGuard device_guard(dev);
    launch_esimd_fused_add_rmsnorm_fp16(
        hidden_states.data_ptr(),
        residual.data_ptr(),
        weight_ptr,
        rows,
        hidden_size,
        eps,
        dev.index());
    return hidden_states;
}

at::Tensor op_esimd_rmsnorm(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    at::Tensor& output,
    double eps) {
    TORCH_CHECK(input.is_xpu(), "input must reside on XPU");
    TORCH_CHECK(output.is_xpu(), "output must reside on XPU");
    const auto dev = input.device();
    TORCH_CHECK(
        output.device() == dev,
        "input and output must be on the same XPU device");
    TORCH_CHECK(
        input.scalar_type() == at::ScalarType::Half,
        "A7X0 ESIMD rmsnorm expects float16 input");
    TORCH_CHECK(
        output.scalar_type() == at::ScalarType::Half,
        "A7X0 ESIMD rmsnorm expects float16 output");
    TORCH_CHECK(
        input.sizes() == output.sizes(),
        "input and output must have identical shape");
    TORCH_CHECK(input.dim() >= 1, "input must be at least 1D");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");

    const int64_t hidden_size = input.size(-1);
    TORCH_CHECK(
        hidden_size >= 16 && (hidden_size % 8 == 0),
        "hidden_size must be >= 16 and divisible by 8 for 16B ESIMD block IO");
    if (input.numel() == 0) {
        return output;
    }

    TORCH_CHECK(
        is_16b_aligned(input.data_ptr()) && is_16b_aligned(output.data_ptr()),
        "input and output must be 16-byte aligned");

    const int64_t rows = input.numel() / hidden_size;

    const void* weight_ptr = nullptr;
    if (weight.has_value()) {
        const at::Tensor& w = *weight;
        TORCH_CHECK(w.is_xpu(), "weight must reside on XPU");
        TORCH_CHECK(
            w.device() == dev,
            "weight must be on the same XPU device");
        TORCH_CHECK(
            w.scalar_type() == at::ScalarType::Half,
            "weight must be float16");
        TORCH_CHECK(
            w.dim() == 1 && w.size(0) == hidden_size,
            "weight shape must match hidden_size");
        TORCH_CHECK(w.is_contiguous(), "weight must be contiguous");
        TORCH_CHECK(is_16b_aligned(w.data_ptr()), "weight must be 16-byte aligned");
        weight_ptr = w.data_ptr();
    }

    const at::DeviceGuard device_guard(dev);
    launch_esimd_rmsnorm_fp16(
        input.data_ptr(),
        weight_ptr,
        output.data_ptr(),
        rows,
        hidden_size,
        eps,
        dev.index());
    return output;
}

}  // namespace vllm_a7x0
