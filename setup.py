"""Setup script for vllm-intel-a7x0.

Pure-Python mode is the default so the OOT plugin installs and tests cleanly
without requiring Intel oneAPI compilers. Set VLLM_A7X0_BUILD_NATIVE=1 on an
Intel oneAPI + PyTorch XPU host to build the _a7x0_C SYCL/ESIMD extension.
"""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import find_packages, setup

ROOT_DIR = Path(__file__).resolve().parent


def _read_version() -> str:
    version_file = ROOT_DIR / "VERSION"
    if version_file.is_file():
        return version_file.read_text(encoding="utf-8").strip()
    return "0.100.2"


def _build_native_enabled() -> bool:
    val = os.environ.get("VLLM_A7X0_BUILD_NATIVE", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


ext_modules = []
cmdclass = {}

if _build_native_enabled():
    from torch.utils.cpp_extension import BuildExtension, SyclExtension

    aot_devices = os.environ.get("VLLM_A7X0_AOT_DEVICES", "acm-g10,acm-g11,dg2")
    sycl_flags = [
        "-O3",
        "-ffast-math",
        "-fsycl",
        "-fsycl-device-code-split=per_kernel",
    ]
    if aot_devices:
        sycl_flags.extend(["-fsycl-targets=spir64_gen", "-Xs", f"-device {aot_devices}"])

    ext_modules.append(
        SyclExtension(
            name="vllm_intel_a7x0._a7x0_C",
            sources=[
                "csrc/a7x0/esimd_gemv_w4a16.sycl",
                "csrc/a7x0/esimd_gemv_fp16.sycl",
                "csrc/a7x0/esimd_rmsnorm_a7x0.sycl",
                "csrc/a7x0/sycl_paged_attn_a7x0.sycl",
                "csrc/a7x0/esimd_act_rope_a7x0.sycl",
                "csrc/a7x0/esimd_int4_ops.cpp",
                "csrc/a7x0/esimd_fp16_ops.cpp",
                "csrc/a7x0/esimd_rmsnorm_ops.cpp",
                "csrc/a7x0/sycl_paged_attn_ops.cpp",
                "csrc/a7x0/esimd_act_rope_ops.cpp",
                "csrc/a7x0/torch_bindings.cpp",
            ],
            include_dirs=[str(ROOT_DIR / "csrc" / "a7x0")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "sycl": sycl_flags,
            },
            extra_link_args=["-Wl,-rpath,$ORIGIN/../../torch/lib"],
        )
    )
    cmdclass["build_ext"] = BuildExtension.with_options(use_ninja=True)

setup(
    name="vllm-intel-a7x0",
    version=_read_version(),
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
