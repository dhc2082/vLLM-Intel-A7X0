#include "arch_utils.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>

namespace vllm_a7x0 {

void launch_esimd_gemv_fp16_a7x0(
    const void* input_data,
    const void* weight_data,
    const void* bias_data,
    void* output_data,
    int M,
    int N,
    int K,
    uint32_t max_compute_units,
    sycl::queue& q);

at::Tensor op_esimd_gemv_fp16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::Tensor& output) {
  TORCH_CHECK(input.is_xpu(), "input must be on XPU");
  TORCH_CHECK(weight.is_xpu(), "weight must be on XPU");
  TORCH_CHECK(output.is_xpu(), "output must be on XPU");

  TORCH_CHECK(input.scalar_type() == at::ScalarType::Half,
              "Arc A7X0 ESIMD FP16 GEMV requires fp16 input");
  TORCH_CHECK(weight.scalar_type() == at::ScalarType::Half,
              "Arc A7X0 ESIMD FP16 GEMV requires fp16 weight");
  TORCH_CHECK(output.scalar_type() == at::ScalarType::Half,
              "Arc A7X0 ESIMD FP16 GEMV requires fp16 output");

  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "input, weight, and output must be contiguous");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2,
              "Expected 2D tensors: input [M, K], weight [N, K], output [M, N]");

  const int64_t M = input.size(0);
  const int64_t K = input.size(1);
  const int64_t N = weight.size(0);

  TORCH_CHECK(M >= 1 && M <= 4,
              "ESIMD FP16 GEMV targets decode M in [1, 4], got M=", M);
  TORCH_CHECK(K % 32 == 0, "K must be divisible by 32, got ", K);
  TORCH_CHECK(weight.size(1) == K, "weight.size(1) must equal K");
  TORCH_CHECK(output.size(0) == M && output.size(1) == N,
              "output shape mismatch");

  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_xpu() && b.is_contiguous(),
                "bias must be contiguous on XPU");
    TORCH_CHECK(b.scalar_type() == at::ScalarType::Half,
                "bias must be fp16");
    TORCH_CHECK(b.numel() == N, "bias numel must equal N");
    bias_ptr = b.data_ptr();
  }

  auto dev_idx = input.get_device();
  auto max_cu = get_max_compute_units(dev_idx);
  auto& queue = get_xpu_queue(dev_idx);

  launch_esimd_gemv_fp16_a7x0(
      input.data_ptr(),
      weight.data_ptr(),
      bias_ptr,
      output.data_ptr(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      max_cu,
      queue);

  return output;
}

}  // namespace vllm_a7x0
