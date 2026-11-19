#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vllm_a7x0 {

bool op_is_dg2_arch(int64_t device_index);
std::string op_get_device_arch_name(int64_t device_index);
std::vector<int64_t> op_get_xe_hpg_capabilities(int64_t device_index);
at::Tensor op_esimd_gemv_w4a16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const std::optional<at::Tensor>& zero_points,
    at::Tensor& output,
    int64_t group_size);
at::Tensor op_esimd_gemv_fp16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::Tensor& output);

}  // namespace vllm_a7x0

TORCH_LIBRARY(_a7x0_C, m) {
  m.def("is_dg2_arch(int device_index=-1) -> bool");
  m.impl("is_dg2_arch", &vllm_a7x0::op_is_dg2_arch);

  m.def("get_device_arch_name(int device_index=-1) -> str");
  m.impl("get_device_arch_name", &vllm_a7x0::op_get_device_arch_name);

  m.def("get_xe_hpg_capabilities(int device_index=-1) -> int[]");
  m.impl("get_xe_hpg_capabilities", &vllm_a7x0::op_get_xe_hpg_capabilities);

  m.def(
      "esimd_gemv_w4a16(Tensor input, Tensor weight, Tensor scale, "
      "Tensor? zero_points, Tensor(a!) output, int group_size=128) -> Tensor");
  m.impl("esimd_gemv_w4a16", torch::kXPU, &vllm_a7x0::op_esimd_gemv_w4a16);

  m.def(
      "esimd_gemv_fp16(Tensor input, Tensor weight, Tensor? bias, "
      "Tensor(a!) output) -> Tensor");
  m.impl("esimd_gemv_fp16", torch::kXPU, &vllm_a7x0::op_esimd_gemv_fp16);
}
