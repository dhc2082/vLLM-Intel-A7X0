#pragma once

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

namespace vllm_a7x0 {

namespace syclex = sycl::ext::oneapi::experimental;

static inline sycl::device get_xpu_raw_device(at::DeviceIndex device_index = -1) {
  auto dev_id =
      (device_index == -1) ? c10::xpu::current_device() : device_index;
  return c10::xpu::get_raw_device(dev_id);
}

static inline sycl::queue& get_xpu_queue(at::DeviceIndex device_index = -1) {
  return c10::xpu::getCurrentXPUStream(device_index).queue();
}

static inline syclex::architecture get_device_architecture(
    at::DeviceIndex device_index = -1) {
  return get_xpu_raw_device(device_index)
      .get_info<syclex::info::device::architecture>();
}

static inline bool is_dg2_g10(at::DeviceIndex device_index = -1) {
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_dg2_g10;
}

static inline bool is_dg2_g11(at::DeviceIndex device_index = -1) {
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_dg2_g11;
}

static inline bool is_dg2_g12(at::DeviceIndex device_index = -1) {
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_dg2_g12;
}

static inline bool is_dg2_arch(at::DeviceIndex device_index = -1) {
  return is_dg2_g10(device_index) || is_dg2_g11(device_index) ||
         is_dg2_g12(device_index);
}

static inline std::string get_device_arch_name(at::DeviceIndex device_index = -1) {
  auto arch = get_device_architecture(device_index);
  if (arch == syclex::architecture::intel_gpu_dg2_g10) {
    return "intel_gpu_dg2_g10";
  }
  if (arch == syclex::architecture::intel_gpu_dg2_g11) {
    return "intel_gpu_dg2_g11";
  }
  if (arch == syclex::architecture::intel_gpu_dg2_g12) {
    return "intel_gpu_dg2_g12";
  }
  return "non_dg2_xpu";
}

static inline uint32_t get_max_compute_units(at::DeviceIndex device_index = -1) {
  return at::xpu::getDeviceProperties(device_index)->max_compute_units;
}

// Arc A770: 32 Xe-cores (512 XVEs); Arc A750: 28 Xe-cores (448 XVEs, 7/8 die)
static inline uint32_t get_xe_cores(at::DeviceIndex device_index = -1) {
  return get_max_compute_units(device_index) / 16;
}

}  // namespace vllm_a7x0
