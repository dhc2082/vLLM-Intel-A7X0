#include <Python.h>
#include <c10/core/DispatchKey.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vllm_a7x0 {

at::Tensor op_xmx_w8a8(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                       const at::Tensor&, const std::optional<at::Tensor>&, at::ScalarType);
at::Tensor op_xmx_w8a8_dynamic(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                               const std::optional<at::Tensor>&, at::ScalarType);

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
at::Tensor op_esimd_silu_and_mul(
    const at::Tensor& input,
    at::Tensor& output);
void op_esimd_rotary_embedding(
    const at::Tensor& positions,
    at::Tensor& query,
    const std::optional<at::Tensor>& key,
    int64_t head_size,
    const at::Tensor& cos_sin_cache,
    bool is_neox_style);

namespace {

at::Tensor meta_xmx_w8a8(const at::Tensor& x, const at::Tensor& w, const at::Tensor&,
                         const at::Tensor&, const std::optional<at::Tensor>&, at::ScalarType dtype) {
  return x.new_empty_symint({x.sym_size(0), w.sym_size(0) * 8}, x.options().dtype(dtype));
}

at::Tensor meta_xmx_w8a8_dynamic(const at::Tensor& x, const at::Tensor& w, const at::Tensor&,
                                 const std::optional<at::Tensor>&, at::ScalarType dtype) {
  return x.new_empty_symint({x.sym_size(0), w.sym_size(0) * 8}, x.options().dtype(dtype));
}

at::Tensor op_meta_esimd_gemv_w4a16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const std::optional<at::Tensor>& zero_points,
    at::Tensor& output,
    int64_t group_size) {
  (void)input;
  (void)weight;
  (void)scale;
  (void)zero_points;
  (void)group_size;
  return output;
}

at::Tensor op_meta_esimd_gemv_fp16(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::Tensor& output) {
  (void)input;
  (void)weight;
  (void)bias;
  return output;
}

at::Tensor op_meta_esimd_fused_add_rmsnorm(
    at::Tensor& hidden_states,
    at::Tensor& residual,
    const std::optional<at::Tensor>& weight,
    double eps) {
  (void)residual;
  (void)weight;
  (void)eps;
  return hidden_states;
}

at::Tensor op_meta_esimd_rmsnorm(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    at::Tensor& output,
    double eps) {
  (void)input;
  (void)weight;
  (void)eps;
  return output;
}

at::Tensor op_meta_paged_attn_decode(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& output,
    double scale,
    double softcap,
    int64_t sliding_window) {
  (void)query;
  (void)key_cache;
  (void)value_cache;
  (void)block_table;
  (void)seq_lens;
  (void)scale;
  (void)softcap;
  (void)sliding_window;
  return output;
}

at::Tensor op_meta_esimd_silu_and_mul(
    const at::Tensor& input,
    at::Tensor& output) {
  (void)input;
  return output;
}

void op_meta_esimd_rotary_embedding(
    const at::Tensor& positions,
    at::Tensor& query,
    const std::optional<at::Tensor>& key,
    int64_t head_size,
    const at::Tensor& cos_sin_cache,
    bool is_neox_style) {
  (void)positions;
  (void)query;
  (void)key;
  (void)head_size;
  (void)cos_sin_cache;
  (void)is_neox_style;
}

}  // namespace

}  // namespace vllm_a7x0

TORCH_LIBRARY(_a7x0_C, m) {
  m.def("xmx_w8a8(Tensor x, Tensor packed_weight, Tensor x_scale, Tensor w_scale, Tensor? bias, ScalarType dtype) -> Tensor");
  m.impl("xmx_w8a8", c10::DispatchKey::XPU, &vllm_a7x0::op_xmx_w8a8);
  m.def("xmx_w8a8_dynamic(Tensor x, Tensor packed_weight, Tensor w_scale, Tensor? bias, ScalarType dtype) -> Tensor");
  m.impl("xmx_w8a8_dynamic", c10::DispatchKey::XPU, &vllm_a7x0::op_xmx_w8a8_dynamic);
  m.def("is_dg2_arch(int device_index=-1) -> bool");
  m.impl("is_dg2_arch", &vllm_a7x0::op_is_dg2_arch);

  m.def("get_device_arch_name(int device_index=-1) -> str");
  m.impl("get_device_arch_name", &vllm_a7x0::op_get_device_arch_name);

  m.def("get_xe_hpg_capabilities(int device_index=-1) -> int[]");
  m.impl("get_xe_hpg_capabilities", &vllm_a7x0::op_get_xe_hpg_capabilities);

  m.def(
      "esimd_gemv_w4a16(Tensor input, Tensor weight, Tensor scale, "
      "Tensor? zero_points, Tensor(a!) output, int group_size=128) -> Tensor(a!)");
  m.impl("esimd_gemv_w4a16", c10::DispatchKey::XPU, &vllm_a7x0::op_esimd_gemv_w4a16);

  m.def(
      "esimd_gemv_fp16(Tensor input, Tensor weight, Tensor? bias, "
      "Tensor(a!) output) -> Tensor(a!)");
  m.impl("esimd_gemv_fp16", c10::DispatchKey::XPU, &vllm_a7x0::op_esimd_gemv_fp16);

  m.def(
      "esimd_fused_add_rmsnorm(Tensor(a!) hidden_states, "
      "Tensor(b!) residual, Tensor? weight, float eps=1e-6) -> Tensor(a!)");
  m.impl(
      "esimd_fused_add_rmsnorm",
      c10::DispatchKey::XPU,
      &vllm_a7x0::op_esimd_fused_add_rmsnorm);

  m.def(
      "esimd_rmsnorm(Tensor input, Tensor? weight, Tensor(a!) output, "
      "float eps=1e-6) -> Tensor(a!)");
  m.impl("esimd_rmsnorm", c10::DispatchKey::XPU, &vllm_a7x0::op_esimd_rmsnorm);

  m.def(
      "paged_attn_decode(Tensor query, Tensor key_cache, Tensor value_cache, "
      "Tensor block_table, Tensor seq_lens, Tensor(a!) output, "
      "float scale, float softcap=0.0, int sliding_window=-1) -> Tensor(a!)");
  m.impl("paged_attn_decode", c10::DispatchKey::XPU, &vllm_a7x0::op_paged_attn_decode);

  m.def("esimd_silu_and_mul(Tensor input, Tensor(a!) output) -> Tensor(a!)");
  m.impl("esimd_silu_and_mul", c10::DispatchKey::XPU, &vllm_a7x0::op_esimd_silu_and_mul);

  m.def(
      "esimd_rotary_embedding(Tensor positions, Tensor(a!) query, "
      "Tensor(b!)? key, int head_size, Tensor cos_sin_cache, "
      "bool is_neox_style) -> ()");
  m.impl(
      "esimd_rotary_embedding",
      c10::DispatchKey::XPU,
      &vllm_a7x0::op_esimd_rotary_embedding);
}

TORCH_LIBRARY_IMPL(_a7x0_C, Meta, m) {
  m.impl("xmx_w8a8", &vllm_a7x0::meta_xmx_w8a8);
  m.impl("xmx_w8a8_dynamic", &vllm_a7x0::meta_xmx_w8a8_dynamic);
  m.impl("esimd_gemv_w4a16", &vllm_a7x0::op_meta_esimd_gemv_w4a16);
  m.impl("esimd_gemv_fp16", &vllm_a7x0::op_meta_esimd_gemv_fp16);
  m.impl("esimd_fused_add_rmsnorm", &vllm_a7x0::op_meta_esimd_fused_add_rmsnorm);
  m.impl("esimd_rmsnorm", &vllm_a7x0::op_meta_esimd_rmsnorm);
  m.impl("paged_attn_decode", &vllm_a7x0::op_meta_paged_attn_decode);
  m.impl("esimd_silu_and_mul", &vllm_a7x0::op_meta_esimd_silu_and_mul);
  m.impl("esimd_rotary_embedding", &vllm_a7x0::op_meta_esimd_rotary_embedding);
}

PyMODINIT_FUNC PyInit__a7x0_C(void) {
  static struct PyModuleDef module = {
      PyModuleDef_HEAD_INIT,
      "_a7x0_C",
      nullptr,
      0,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
  };
  return PyModule_Create(&module);
}
