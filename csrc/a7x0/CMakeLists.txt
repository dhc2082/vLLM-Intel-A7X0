cmake_minimum_required(VERSION 3.26)
project(vllm_intel_a7x0_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Development.Module)
find_package(Torch REQUIRED)

if(DEFINED ENV{VLLM_A7X0_AOT_DEVICES} AND NOT "$ENV{VLLM_A7X0_AOT_DEVICES}" STREQUAL "")
  set(_DEFAULT_AOT_DEVICES "$ENV{VLLM_A7X0_AOT_DEVICES}")
elseif(DEFINED ENV{VLLM_XPU_AOT_DEVICES} AND NOT "$ENV{VLLM_XPU_AOT_DEVICES}" STREQUAL "")
  set(_DEFAULT_AOT_DEVICES "$ENV{VLLM_XPU_AOT_DEVICES}")
else()
  set(_DEFAULT_AOT_DEVICES "acm-g10,acm-g11,dg2")
endif()

set(VLLM_A7X0_AOT_DEVICES
    "${_DEFAULT_AOT_DEVICES}"
    CACHE STRING "Intel Arc A7X0 AOT device targets")

set(A7X0_SYCL_ONLY_SOURCES
    "arch_query.sycl"
    "esimd_gemv_w4a16.sycl"
    "esimd_gemv_fp16.sycl"
    "xmx_w8a8.sycl"
    "esimd_rmsnorm_a7x0.sycl"
    "sycl_paged_attn_a7x0.sycl"
    "esimd_act_rope_a7x0.sycl")

set(A7X0_HOST_CPP_SOURCES
    "esimd_int4_ops.cpp"
    "esimd_fp16_ops.cpp"
    "esimd_rmsnorm_ops.cpp"
    "sycl_paged_attn_ops.cpp"
    "esimd_act_rope_ops.cpp"
    "torch_bindings.cpp")

set_source_files_properties(
    ${A7X0_SYCL_ONLY_SOURCES}
    PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-fsycl;-fsycl-device-code-split=per_kernel;-fsycl-targets=spir64_gen;-Xs;-device ${VLLM_A7X0_AOT_DEVICES}")

python_add_library(_a7x0_C MODULE ${A7X0_SYCL_ONLY_SOURCES} ${A7X0_HOST_CPP_SOURCES})
target_include_directories(_a7x0_C PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                           ${TORCH_INCLUDE_DIRS})

target_compile_definitions(_a7x0_C PRIVATE TORCH_EXTENSION_NAME=_a7x0_C)
target_compile_options(_a7x0_C PRIVATE -O3 -DNDEBUG)

target_link_libraries(_a7x0_C PRIVATE torch ${TORCH_LIBRARIES} sycl)
target_link_options(
  _a7x0_C PRIVATE -fsycl -fsycl-targets=spir64_gen
  "-Xsycl-target-backend=spir64_gen" "-device ${VLLM_A7X0_AOT_DEVICES}")

install(TARGETS _a7x0_C LIBRARY DESTINATION vllm_intel_a7x0)
