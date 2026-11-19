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
at::Tensor op_esimd_fused_add_rmsnorm(
    at::Tensor& hidden_states,
    at::Tensor& residual,
    const std::optional<at::Tensor>& weight,
    double eps);
at::Tensor op_esimd_rmsnorm(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    at::Tensor& output,
    double eps);
at::Tensor op_paged_attn_decode(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& output,
    double scale,
    double softcap,
    int64_t sliding_window);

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

  m.def(
      "esimd_fused_add_rmsnorm(Tensor(a!) hidden_states, "
      "Tensor(b!) residual, Tensor? weight, float eps=1e-6) -> Tensor");
  m.impl(
      "esimd_fused_add_rmsnorm",
      torch::kXPU,
      &vllm_a7x0::op_esimd_fused_add_rmsnorm);

  m.def(
      "esimd_rmsnorm(Tensor input, Tensor? weight, Tensor(a!) output, "
      "float eps=1e-6) -> Tensor");
  m.impl("esimd_rmsnorm", torch::kXPU, &vllm_a7x0::op_esimd_rmsnorm);

  m.def(
      "paged_attn_decode(Tensor query, Tensor key_cache, Tensor value_cache, "
      "Tensor block_table, Tensor seq_lens, Tensor(a!) output, "
      "float scale, float softcap=0.0, int sliding_window=-1) -> Tensor");
  m.impl("paged_attn_decode", torch::kXPU, &vllm_a7x0::op_paged_attn_decode);
}
