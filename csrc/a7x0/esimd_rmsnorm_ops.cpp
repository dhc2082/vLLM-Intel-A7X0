// SPDX-License-Identifier: Apache-2.0
// PyTorch ATen wrappers for Intel Arc A7X0 ESIMD Fused Add-RMSNorm & RMSNorm.

#include <ATen/ATen.h>
#include <torch/library.h>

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

at::Tensor op_esimd_fused_add_rmsnorm(
    at::Tensor& hidden_states,
    at::Tensor& residual,
    const std::optional<at::Tensor>& weight,
    double eps) {
    TORCH_CHECK(hidden_states.is_xpu(), "hidden_states must reside on XPU");
    TORCH_CHECK(residual.is_xpu(), "residual must reside on XPU");
    TORCH_CHECK(
        hidden_states.device() == residual.device(),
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
    TORCH_CHECK(hidden_size >= 16, "hidden_size must be >= 16");
    const int64_t rows = hidden_states.numel() / hidden_size;

    const void* weight_ptr = nullptr;
    if (weight.has_value()) {
        const at::Tensor& w = *weight;
        TORCH_CHECK(w.is_xpu(), "weight must reside on XPU");
        TORCH_CHECK(
            w.device() == hidden_states.device(),
            "weight must be on the same XPU device");
        TORCH_CHECK(
            w.scalar_type() == at::ScalarType::Half,
            "weight must be float16");
        TORCH_CHECK(
            w.dim() == 1 && w.size(0) == hidden_size,
            "weight shape must match hidden_size");
        TORCH_CHECK(w.is_contiguous(), "weight must be contiguous");
        weight_ptr = w.data_ptr();
    }

    launch_esimd_fused_add_rmsnorm_fp16(
        hidden_states.data_ptr(),
        residual.data_ptr(),
        weight_ptr,
        rows,
        hidden_size,
        eps,
        hidden_states.device().index());
    return hidden_states;
}

at::Tensor op_esimd_rmsnorm(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    at::Tensor& output,
    double eps) {
    TORCH_CHECK(input.is_xpu(), "input must reside on XPU");
    TORCH_CHECK(output.is_xpu(), "output must reside on XPU");
    TORCH_CHECK(
        input.device() == output.device(),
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
    TORCH_CHECK(hidden_size >= 16, "hidden_size must be >= 16");
    const int64_t rows = input.numel() / hidden_size;

    const void* weight_ptr = nullptr;
    if (weight.has_value()) {
        const at::Tensor& w = *weight;
        TORCH_CHECK(w.is_xpu(), "weight must reside on XPU");
        TORCH_CHECK(
            w.device() == input.device(),
            "weight must be on the same XPU device");
        TORCH_CHECK(
            w.scalar_type() == at::ScalarType::Half,
            "weight must be float16");
        TORCH_CHECK(
            w.dim() == 1 && w.size(0) == hidden_size,
            "weight shape must match hidden_size");
        TORCH_CHECK(w.is_contiguous(), "weight must be contiguous");
        weight_ptr = w.data_ptr();
    }

    launch_esimd_rmsnorm_fp16(
        input.data_ptr(),
        weight_ptr,
        output.data_ptr(),
        rows,
        hidden_size,
        eps,
        input.device().index());
    return output;
}

}  // namespace vllm_a7x0
