#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <climits>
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
    int64_t device_index);

namespace {

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

}  // namespace

at::Tensor op_esimd_gemv_fp16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::Tensor& output) {
  TORCH_CHECK(input.is_xpu(), "input must be on XPU");
  TORCH_CHECK(weight.is_xpu(), "weight must be on XPU");
  TORCH_CHECK(output.is_xpu(), "output must be on XPU");

  const auto dev = input.device();
  TORCH_CHECK(
      weight.device() == dev && output.device() == dev,
      "input, weight, and output must reside on the same XPU device");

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
  TORCH_CHECK(N > 0 && K > 0, "N and K must be positive");
  TORCH_CHECK(N <= INT_MAX && K <= INT_MAX, "N and K must fit in 32-bit int");
  TORCH_CHECK(K % 32 == 0, "K must be divisible by 32, got ", K);
  TORCH_CHECK(weight.size(1) == K, "weight.size(1) must equal K");
  TORCH_CHECK(output.size(0) == M && output.size(1) == N,
              "output shape mismatch");
  TORCH_CHECK(is_16b_aligned(input.data_ptr()) &&
                  is_16b_aligned(weight.data_ptr()),
              "input and weight data pointers must be 16-byte aligned for ESIMD block_load");

  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_xpu() && b.device() == dev && b.is_contiguous(),
                "bias must be contiguous on the same XPU device");
    TORCH_CHECK(b.scalar_type() == at::ScalarType::Half,
                "bias must be fp16");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == N,
                "bias must be 1D with shape [N]");
    bias_ptr = b.data_ptr();
  }

  const at::DeviceGuard device_guard(dev);
  launch_esimd_gemv_fp16_a7x0(
      input.data_ptr(),
      weight.data_ptr(),
      bias_ptr,
      output.data_ptr(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      dev.index());

  return output;
}

}  // namespace vllm_a7x0
