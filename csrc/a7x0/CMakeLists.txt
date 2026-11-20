cmake_minimum_required(VERSION 3.26)
project(vllm_intel_a7x0_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Development.Module)
find_package(Torch REQUIRED)

set(VLLM_A7X0_AOT_DEVICES
    "acm-g10,acm-g11,dg2"
    CACHE STRING "Intel Arc A7X0 AOT device targets")

set(A7X0_SYCL_SOURCES
    "esimd_gemv_w4a16.sycl"
    "esimd_gemv_fp16.sycl"
    "esimd_rmsnorm_a7x0.sycl"
    "sycl_paged_attn_a7x0.sycl"
    "esimd_act_rope_a7x0.sycl"
    "esimd_int4_ops.cpp"
    "esimd_fp16_ops.cpp"
    "esimd_rmsnorm_ops.cpp"
    "sycl_paged_attn_ops.cpp"
    "esimd_act_rope_ops.cpp"
    "torch_bindings.cpp")

set_source_files_properties(
    "esimd_gemv_w4a16.sycl"
    "esimd_gemv_fp16.sycl"
    "esimd_rmsnorm_a7x0.sycl"
    "sycl_paged_attn_a7x0.sycl"
    "esimd_act_rope_a7x0.sycl"
    PROPERTIES LANGUAGE CXX)

python_add_library(_a7x0_C MODULE ${A7X0_SYCL_SOURCES})
target_include_directories(_a7x0_C PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                           ${TORCH_INCLUDE_DIRS})

target_compile_options(
  _a7x0_C
  PRIVATE -O3
          -ffast-math
          -fsycl
          -fsycl-device-code-split=per_kernel
          -x
          c++)

target_link_libraries(_a7x0_C PRIVATE torch ${TORCH_LIBRARIES} sycl ze_loader)
target_link_options(
  _a7x0_C PRIVATE -fsycl -fsycl-targets=spir64_gen
  "-Xsycl-target-backend=spir64_gen" "-device ${VLLM_A7X0_AOT_DEVICES}")

install(TARGETS _a7x0_C LIBRARY DESTINATION vllm_intel_a7x0)
