#include "arch_utils.h"

#include <ATen/ATen.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <vector>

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
    uint32_t max_compute_units,
    sycl::queue& q);

bool op_is_dg2_arch(int64_t device_index) {
  return is_dg2_arch(static_cast<at::DeviceIndex>(device_index));
}

std::string op_get_device_arch_name(int64_t device_index) {
  return get_device_arch_name(static_cast<at::DeviceIndex>(device_index));
}

std::vector<int64_t> op_get_xe_hpg_capabilities(int64_t device_index) {
  auto dev = get_xpu_raw_device(static_cast<at::DeviceIndex>(device_index));
  auto max_cu = static_cast<int64_t>(
      dev.get_info<sycl::info::device::max_compute_units>());
  auto xe_cores = max_cu / 16;
  auto local_mem =
      static_cast<int64_t>(dev.get_info<sycl::info::device::local_mem_size>());
  auto max_wg = static_cast<int64_t>(
      dev.get_info<sycl::info::device::max_work_group_size>());
  return {max_cu, xe_cores, local_mem, max_wg};
}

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

  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2,
              "Expected 2D tensors: input [M, K], weight [N, K/2], output [M, N]");

  const int64_t M = input.size(0);
  const int64_t K = input.size(1);
  const int64_t N = weight.size(0);

  TORCH_CHECK(M >= 1 && M <= 4,
              "ESIMD GEMV targets decode M in [1, 4], got M=", M);
  TORCH_CHECK(K % 128 == 0, "K must be divisible by 128, got ", K);
  TORCH_CHECK(weight.size(1) == K / 2, "weight.size(1) must equal K / 2");
  TORCH_CHECK(output.size(0) == M && output.size(1) == N,
              "output shape mismatch");

  const void* zp_ptr = nullptr;
  if (zero_points.has_value()) {
    const auto& zp = zero_points.value();
    TORCH_CHECK(zp.is_xpu() && zp.is_contiguous(),
                "zero_points must be contiguous on XPU");
    TORCH_CHECK(zp.scalar_type() == at::ScalarType::Byte,
                "zero_points must be uint8 packed nibbles");
    zp_ptr = zp.data_ptr();
  }

  auto dev_idx = input.get_device();
  auto max_cu = get_max_compute_units(dev_idx);
  auto& queue = get_xpu_queue(dev_idx);

  launch_esimd_gemv_w4a16_a7x0(
      input.data_ptr(),
      weight.data_ptr(),
      scale.data_ptr(),
      zp_ptr,
      output.data_ptr(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      max_cu,
      queue);

  return output;
}

}  // namespace vllm_a7x0
