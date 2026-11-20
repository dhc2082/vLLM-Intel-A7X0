#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <climits>
#include <cstdint>
#include <optional>

namespace vllm_a7x0 {

void launch_esimd_gemv_w4a16_a7x0(
    const void* input_data,
    const void* weight_data,
    const void* scale_data,
    const void* zp_data,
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

at::Tensor op_esimd_gemv_w4a16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const std::optional<at::Tensor>& zero_points,
    at::Tensor& output,
    int64_t group_size) {
  TORCH_CHECK(input.is_xpu(), "input must be on XPU");
  TORCH_CHECK(weight.is_xpu(), "weight must be on XPU");
  TORCH_CHECK(scale.is_xpu(), "scale must be on XPU");
  TORCH_CHECK(output.is_xpu(), "output must be on XPU");

  const auto dev = input.device();
  TORCH_CHECK(
      weight.device() == dev && scale.device() == dev &&
          output.device() == dev,
      "input, weight, scale, and output must reside on the same XPU device");

  TORCH_CHECK(input.scalar_type() == at::ScalarType::Half,
              "Arc A7X0 ESIMD W4A16 requires fp16 input");
  TORCH_CHECK(scale.scalar_type() == at::ScalarType::Half,
              "Arc A7X0 ESIMD W4A16 requires fp16 scale");
  TORCH_CHECK(output.scalar_type() == at::ScalarType::Half,
              "Arc A7X0 ESIMD W4A16 requires fp16 output");
  TORCH_CHECK(weight.scalar_type() == at::ScalarType::Byte,
              "weight must be uint8 [N, K/2] packed int4");
  TORCH_CHECK(group_size == 128,
              "Arc A7X0 ESIMD W4A16 currently requires group_size == 128");

  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  scale.is_contiguous() && output.is_contiguous(),
              "All tensors must be contiguous");

  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2 &&
                  scale.dim() == 2,
              "Expected 2D tensors: input [M, K], weight [N, K/2], scale [N, K/128], output [M, N]");

  const int64_t M = input.size(0);
  const int64_t K = input.size(1);
  const int64_t N = weight.size(0);
  const int64_t n_groups = K / group_size;

  TORCH_CHECK(M >= 1 && M <= 4,
              "ESIMD GEMV targets decode M in [1, 4], got M=", M);
  TORCH_CHECK(N > 0 && K > 0, "N and K must be positive");
  TORCH_CHECK(N <= INT_MAX && K <= INT_MAX, "N and K must fit in 32-bit int");
  TORCH_CHECK(K % 128 == 0, "K must be divisible by 128, got ", K);
  TORCH_CHECK(weight.size(1) == K / 2, "weight.size(1) must equal K / 2");
  TORCH_CHECK(scale.size(0) == N && scale.size(1) == n_groups,
              "scale shape must match [N, K/128]");
  TORCH_CHECK(output.size(0) == M && output.size(1) == N,
              "output shape mismatch");
  TORCH_CHECK(is_16b_aligned(input.data_ptr()) &&
                  is_16b_aligned(weight.data_ptr()),
              "input and weight data pointers must be 16-byte aligned for ESIMD block_load");

  const void* zp_ptr = nullptr;
  if (zero_points.has_value()) {
    const auto& zp = zero_points.value();
    TORCH_CHECK(zp.is_xpu() && zp.device() == dev && zp.is_contiguous(),
                "zero_points must be contiguous on the same XPU device");
    TORCH_CHECK(zp.scalar_type() == at::ScalarType::Byte,
                "zero_points must be uint8 packed nibbles");
    TORCH_CHECK(zp.dim() == 2 && zp.size(0) == N &&
                    zp.size(1) == (n_groups + 1) / 2,
                "zero_points shape must match [N, (K/128 + 1) / 2]");
    zp_ptr = zp.data_ptr();
  }

  const at::DeviceGuard device_guard(dev);
  launch_esimd_gemv_w4a16_a7x0(
      input.data_ptr(),
      weight.data_ptr(),
      scale.data_ptr(),
      zp_ptr,
      output.data_ptr(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      dev.index());

  return output;
}

}  // namespace vllm_a7x0
