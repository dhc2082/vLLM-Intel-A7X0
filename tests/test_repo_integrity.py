import ast
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))


class TestRepoIntegrityAndPatches(unittest.TestCase):
    def test_version_decimal_carry_rule(self) -> None:
        from bump_version import increment_version

        self.assertEqual(increment_version("0.100.0"), "0.100.1")
        self.assertEqual(increment_version("0.100.8"), "0.100.9")
        self.assertEqual(increment_version("0.100.9"), "0.101.0")
        self.assertEqual(increment_version("1.100.1"), "1.100.2")
        self.assertEqual(increment_version("1.999.9"), "2.000.0")

    def test_python_files_ast_valid(self) -> None:
        for py_dir in (
            ROOT_DIR / "python",
            ROOT_DIR / "scripts",
            ROOT_DIR / "benchmarks",
            ROOT_DIR / "tests",
        ):
            for py_file in py_dir.rglob("*.py"):
                source = py_file.read_text(encoding="utf-8")
                ast.parse(source, filename=str(py_file))

    def test_patches_dry_run_and_patched_vllm_ast_valid(self) -> None:
        res = subprocess.run(
            ["bash", str(ROOT_DIR / "scripts" / "apply_patches.sh"), "--check"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)

        # Verify ALL patched vLLM Python files still parse cleanly when applied sequentially
        patched_rel_files = [
            "vllm/triton_utils/tensor_descriptor.py",
            "vllm/v1/attention/backends/triton_attn.py",
            "vllm/v1/attention/ops/triton_unified_attention.py",
            "vllm/v1/attention/ops/triton_reshape_and_cache_flash.py",
            "vllm/model_executor/layers/fused_moe/fused_moe.py",
            "vllm/model_executor/layers/fused_moe/utils.py",
            "vllm/model_executor/layers/fused_moe/experts/xpu_moe.py",
            "vllm/model_executor/layers/fused_moe/oracle/unquantized.py",
            "vllm/model_executor/layers/fused_moe/oracle/int_wna16.py",
            "vllm/model_executor/layers/fused_moe/oracle/fp8.py",
            "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py",
            "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_mxfp4.py",
            "vllm/model_executor/layers/quantization/inc/schemes/inc_mxfp4_moe.py",
            "vllm/platforms/xpu.py",
            "vllm/distributed/parallel_state.py",
            "vllm/utils/torch_utils.py",
            "vllm/model_executor/layers/utils.py",
            "vllm/model_executor/layers/vocab_parallel_embedding.py",
            "vllm/model_executor/kernels/linear/mixed_precision/xpu.py",
            "vllm/model_executor/kernels/linear/scaled_mm/xpu.py",
            "vllm/model_executor/kernels/linear/scaled_mm/pytorch.py",
            "vllm/model_executor/kernels/linear/scaled_mm/triton.py",
            "vllm/model_executor/kernels/linear/mxfp4/xpu.py",
            "vllm/model_executor/kernels/linear/mxfp4/pytorch.py",
            "vllm/model_executor/kernels/linear/mxfp8/xpu.py",
            "vllm/model_executor/kernels/linear/mxfp8/pytorch.py",
        ]
        patch_files = sorted((ROOT_DIR / "patches" / "vllm").glob("*.patch"))
        self.assertGreaterEqual(len(patch_files), 6)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for rel in patched_rel_files:
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT_DIR / "third_party" / "vllm" / rel, dst)

            for patch_file in patch_files:
                apply_res = subprocess.run(
                    ["patch", "-d", str(tmp_root), "-p1", "--forward"],
                    input=patch_file.read_text(encoding="utf-8"),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    apply_res.returncode,
                    0,
                    msg=f"{patch_file.name}: {apply_res.stdout}\n{apply_res.stderr}",
                )

            for rel in patched_rel_files:
                p = tmp_root / rel
                ast.parse(p.read_text(encoding="utf-8"), filename=rel)

        # Verify ALL patches under patches/vllm-xpu-kernels apply cumulatively in order
        xk_patched_rel_files = [
            "CMakeLists.txt",
            "cmake/Modules/FindoneDNN.cmake",
            "csrc/moe/grouped_topk.cpp",
            "csrc/moe/topk.cpp",
            "csrc/moe/topk_softplus_sqrt_kernels.cpp",
            "csrc/utils.h",
            "csrc/xpu/attn/attn_interface.cpp",
            "csrc/xpu/grouped_gemm/grouped_gemm_interface.cpp",
            "csrc/xpu/grouped_gemm/moe_shared_fused_interface.cpp",
            "csrc/xpu/ops.h",
            "csrc/xpu/sampler/topk_topp_sampler.cpp",
            "csrc/xpu/utils.cpp",
            "csrc/xpu/torch_bindings.cpp",
            "setup.py",
        ]
        xk_patches = sorted(
            (ROOT_DIR / "patches" / "vllm-xpu-kernels").glob("*.patch")
        )
        self.assertGreaterEqual(len(xk_patches), 5)
        with tempfile.TemporaryDirectory() as xktmp:
            xk_root = Path(xktmp)
            for rel in xk_patched_rel_files:
                dst = xk_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT_DIR / "third_party" / "vllm-xpu-kernels" / rel, dst)

            for xk_patch in xk_patches:
                xk_apply = subprocess.run(
                    ["patch", "-d", str(xk_root), "-p1", "--forward"],
                    input=xk_patch.read_text(encoding="utf-8"),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    xk_apply.returncode,
                    0,
                    msg=f"{xk_patch.name}: {xk_apply.stdout}\n{xk_apply.stderr}",
                )

            setup_src = (xk_root / "setup.py").read_text(encoding="utf-8")
            ast.parse(setup_src, filename="setup.py")
            self.assertIn("_is_dg2_only_aot", setup_src)
            self.assertIn("FETCHCONTENT_SOURCE_DIR_", setup_src)
            find_onednn_src = (
                xk_root / "cmake" / "Modules" / "FindoneDNN.cmake"
            ).read_text(encoding="utf-8")
            self.assertIn("ENV{FETCHCONTENT_SOURCE_DIR_ONEDNN}", find_onednn_src)
            for rel in (
                "csrc/xpu/attn/attn_interface.cpp",
                "csrc/xpu/grouped_gemm/grouped_gemm_interface.cpp",
                "csrc/xpu/grouped_gemm/moe_shared_fused_interface.cpp",
            ):
                iface_txt = (xk_root / rel).read_text(encoding="utf-8")
                self.assertIn('#include "utils.h"', iface_txt, msg=rel)
                self.assertNotIn('#include "csrc/utils.h"', iface_txt, msg=rel)
            # Issue #6: MoE kernels narrow routed_scaling_factor to float on device; sampler gated on XE2/XE3P
            for moe_rel in (
                "csrc/moe/grouped_topk.cpp",
                "csrc/moe/topk.cpp",
                "csrc/moe/topk_softplus_sqrt_kernels.cpp",
            ):
                moe_txt = (xk_root / moe_rel).read_text(encoding="utf-8")
                self.assertIn("float routed_scaling_factor;", moe_txt, msg=moe_rel)
                self.assertNotIn("double routed_scaling_factor;", moe_txt, msg=moe_rel)
                self.assertIn("static_cast<float>(routed_scaling_factor)", moe_txt, msg=moe_rel)
            sampler_txt = (
                xk_root / "csrc" / "xpu" / "sampler" / "topk_topp_sampler.cpp"
            ).read_text(encoding="utf-8")
            self.assertIn(
                "#if defined(VLLM_XPU_ENABLE_XE2) || defined(VLLM_XPU_ENABLE_XE3P)",
                sampler_txt,
            )
            self.assertIn("VLLM_XPU_USE_SAMPLER_KERNEL=0", sampler_txt)
            self.assertIn(
                "is_xe_hpg_arch",
                (xk_root / "csrc" / "xpu" / "torch_bindings.cpp").read_text(
                    encoding="utf-8"
                ),
            )

    def test_dg2_sycl_kernels_free_of_banned_intrinsics(self) -> None:
        csrc_dir = ROOT_DIR / "csrc" / "a7x0"
        expected_kernels = [
            "esimd_gemv_w4a16.sycl",
            "esimd_gemv_fp16.sycl",
            "esimd_rmsnorm_a7x0.sycl",
            "sycl_paged_attn_a7x0.sycl",
            "esimd_act_rope_a7x0.sycl",
        ]
        for fname in expected_kernels:
            text = (csrc_dir / fname).read_text(encoding="utf-8")
            self.assertNotIn("lsc_load_2d", text, msg=f"{fname} must not use 2D block I/O")
            self.assertNotIn("lsc_store_2d", text, msg=f"{fname} must not use 2D block I/O")
            # Strip comments before scanning for `double` compute usage (launch API accepts double)
            non_comment = "\n".join(
                line for line in text.splitlines() if not line.lstrip().startswith("//")
            )
            self.assertNotIn("sycl::vec<double", non_comment)
            self.assertNotIn("simd<double", non_comment)
            self.assertNotIn(
                "[=](sycl::nd_item",
                non_comment,
                msg=f"{fname} must use named SYCL kernel functors (Issue #8)",
            )
        self.assertIn(
            "struct SyclPagedAttnDecodeKernel",
            (csrc_dir / "sycl_paged_attn_a7x0.sycl").read_text(encoding="utf-8"),
        )

        bindings = (csrc_dir / "torch_bindings.cpp").read_text(encoding="utf-8")
        for op_name in (
            "esimd_gemv_w4a16",
            "esimd_gemv_fp16",
            "esimd_fused_add_rmsnorm",
            "esimd_rmsnorm",
            "paged_attn_decode",
            "esimd_silu_and_mul",
            "esimd_rotary_embedding",
        ):
            self.assertIn(op_name, bindings)
        self.assertIn("#include <c10/core/DispatchKey.h>", bindings)
        self.assertIn("c10::DispatchKey::XPU", bindings)
        self.assertNotIn("torch::kXPU", bindings)
        self.assertIn("PyInit__a7x0_C", bindings)
        self.assertIn("TORCH_LIBRARY_IMPL(_a7x0_C, Meta, m)", bindings)
        self.assertIn("-> Tensor(a!)", bindings)

    def test_native_module_export_meta_and_build_order(self) -> None:
        csrc_dir = ROOT_DIR / "csrc" / "a7x0"
        self.assertTrue((csrc_dir / "arch_query.sycl").is_file())
        for cpp_file in csrc_dir.glob("*.cpp"):
            text = cpp_file.read_text(encoding="utf-8")
            self.assertNotIn("arch_utils.h", text, msg=f"{cpp_file.name} must not include SYCL headers")
            if cpp_file.name != "torch_bindings.cpp":
                self.assertIn("DeviceGuard", text, msg=f"{cpp_file.name} missing DeviceGuard")

        for build_file in (ROOT_DIR / "setup.py", csrc_dir / "CMakeLists.txt"):
            btxt = build_file.read_text(encoding="utf-8")
            self.assertNotIn("-ffast-math", btxt)
            self.assertIn("TORCH_EXTENSION_NAME=_a7x0_C", btxt)
            self.assertIn("arch_query.sycl", btxt)

        build_sh = (ROOT_DIR / "scripts" / "build_a7x0.sh").read_text(encoding="utf-8")
        dockerfile = (ROOT_DIR / "docker" / "Dockerfile.a7x0").read_text(encoding="utf-8")
        for script_txt in (build_sh, dockerfile):
            self.assertIn("TORCH_XPU_ARCH_LIST", script_txt)
            req_pos = script_txt.index("requirements/xpu.txt")
            xk_pos = script_txt.rindex("./third_party/vllm-xpu-kernels" if "./third_party/vllm-xpu-kernels" in script_txt else "third_party/vllm-xpu-kernels\"")
            self.assertLess(req_pos, xk_pos, msg="requirements/xpu.txt must run BEFORE local vllm-xpu-kernels build")

        fp16_sycl = (csrc_dir / "esimd_gemv_fp16.sycl").read_text(encoding="utf-8")
        self.assertNotIn("DISPATCH_A7X0_FP16_KS(512", fp16_sycl)
        self.assertNotIn("DISPATCH_A7X0_FP16_KS(256", fp16_sycl)
        rms_sycl = (csrc_dir / "esimd_rmsnorm_a7x0.sycl").read_text(encoding="utf-8")
        self.assertNotIn("<256,", rms_sycl)
        pa_sycl = (csrc_dir / "sycl_paged_attn_a7x0.sycl").read_text(encoding="utf-8")
        self.assertNotIn("infinity()", pa_sycl)

    def test_gitignore_whitelist_rejects_unlisted_paths(self) -> None:
        res = subprocess.run(
            ["git", "check-ignore", "-q", "unlisted_temp_file.txt"],
            cwd=ROOT_DIR,
            check=False,
        )
        self.assertEqual(res.returncode, 0)

        res_tracked = subprocess.run(
            ["git", "check-ignore", "-q", "python/vllm_intel_a7x0/platform.py"],
            cwd=ROOT_DIR,
            check=False,
        )
        self.assertNotEqual(res_tracked.returncode, 0)

    def test_stage_b_patch_invariants_and_oot_keys(self) -> None:
        patch_0001 = (ROOT_DIR / "patches" / "vllm" / "0001-a7x0-triton-td-and-moe-guard.patch").read_text(encoding="utf-8")
        patch_0002 = (ROOT_DIR / "patches" / "vllm" / "0002-a7x0-memory-allreduce-and-linear.patch").read_text(encoding="utf-8")
        patch_0003 = (ROOT_DIR / "patches" / "vllm" / "0003-a7x0-triton-grf-configs.patch").read_text(encoding="utf-8")
        patch_0005 = (ROOT_DIR / "patches" / "vllm" / "0005-a7x0-quant-and-moe-fp8-mxfp-guards.patch").read_text(encoding="utf-8")

        self.assertIn("vllm/triton_utils/tensor_descriptor.py", patch_0001)
        self.assertIn("supports_triton_2d_block_io", patch_0001)

        self.assertIn("is_xe_hpg", patch_0002)
        self.assertNotIn("if current_platform.is_xpu():\n+        tensor = tensor.clone()", patch_0002)
        self.assertIn("vllm/utils/torch_utils.py", patch_0002)
        self.assertIn("prepare_w4a16_esimd_cache", patch_0002)

        self.assertNotIn("dg2_block_m", patch_0003)

        self.assertIn("scaled_mm/triton.py", patch_0005)
        self.assertIn("TritonFp8BlockScaledMM", patch_0005)
        self.assertIn("supports_kv_cache_dtype", patch_0005)
        self.assertIn("triton_reshape_and_cache_flash.py", patch_0005)
        self.assertIn("_get_priority_backends_for_gpt_oss", patch_0005)
        self.assertIn("inc_mxfp4_moe.py", patch_0005)

        ops_txt = (ROOT_DIR / "python" / "vllm_intel_a7x0" / "ops_routing.py").read_text(encoding="utf-8")
        self.assertIn('reg_name = "SiluAndMul"', ops_txt)
        self.assertIn('reg_name = "RMSNorm"', ops_txt)
        self.assertNotIn('reg_name = "silu_and_mul"', ops_txt)
        self.assertNotIn('reg_name = "rms_norm"', ops_txt)
        self.assertIn("RotaryEmbedding", ops_txt)

    def test_docker_build_scripts_and_offline_onednn_override(self) -> None:
        import os

        dockerfile = (ROOT_DIR / "docker" / "Dockerfile.a7x0").read_text(
            encoding="utf-8"
        )
        build_sh = (ROOT_DIR / "scripts" / "build_a7x0.sh").read_text(
            encoding="utf-8"
        )
        root_setup = (ROOT_DIR / "setup.py").read_text(encoding="utf-8")

        # Issue #1: valid Intel DL Essentials devel tag + non-conflicting base GPU packages
        self.assertIn(
            "intel/deep-learning-essentials:2026.0.0-devel-ubuntu24.04", dockerfile
        )
        self.assertNotIn("2026.0-ubuntu24.04", dockerfile)
        self.assertNotIn("intel-omix-dev", dockerfile)
        self.assertNotIn("noble unified", dockerfile)
        for pkg in ("libze-dev", "libze-intel-gpu1", "intel-ocloc", "intel-opencl-icd"):
            self.assertIn(pkg, dockerfile)

        # Issue #2: venv runtime libs must precede setvars oneAPI paths in LD_LIBRARY_PATH
        setvars_pos = dockerfile.index("setvars.sh")
        ld_build_pos = dockerfile.index('export LD_LIBRARY_PATH="${VIRTUAL_ENV}/lib')
        xk_docker_pos = dockerfile.index("./third_party/vllm-xpu-kernels")
        self.assertLess(setvars_pos, ld_build_pos)
        self.assertLess(ld_build_pos, xk_docker_pos)
        self.assertIn('LD_LIBRARY_PATH="${VIRTUAL_ENV}/lib:', dockerfile)

        # Issue #4: initialize oneAPI setvars.sh before enabling bash nounset/errexit
        setvars_cmd_pos = dockerfile.index(
            "source /opt/intel/oneapi/setvars.sh --force"
        )
        strict_cmd_pos = dockerfile.index("set -euo pipefail")
        self.assertLess(setvars_cmd_pos, strict_cmd_pos)

        sh_req_pos = build_sh.index("requirements/xpu.txt")
        sh_ld_pos = build_sh.index('export LD_LIBRARY_PATH="$VENV_DIR/lib')
        sh_xk_pos = build_sh.rindex('third_party/vllm-xpu-kernels"')
        self.assertLess(sh_req_pos, sh_ld_pos)
        self.assertLess(sh_ld_pos, sh_xk_pos)
        self.assertIn("$ORIGIN/../../../../lib", root_setup)

        # Issue #5: DG2 grouped GEMM & attn interfaces resolve utils.h via target PRIVATE csrc
        cmake_utils = (
            ROOT_DIR / "third_party" / "vllm-xpu-kernels" / "cmake" / "utils.cmake"
        ).read_text(encoding="utf-8")
        self.assertIn("target_include_directories(${GPU_MOD_NAME} PRIVATE csrc", cmake_utils)
        xk_patch_0004 = (
            ROOT_DIR
            / "patches"
            / "vllm-xpu-kernels"
            / "0004-dg2-grouped-gemm-utils-include.patch"
        )
        self.assertTrue(xk_patch_0004.is_file())

        # Issue #6: DG2 AOT avoids device FP64 in MoE and gates fused sampler kernel
        xk_patch_0005 = (
            ROOT_DIR
            / "patches"
            / "vllm-xpu-kernels"
            / "0005-dg2-no-fp64-moe-and-sampler-gate.patch"
        )
        self.assertTrue(xk_patch_0005.is_file())
        self.assertIn('VLLM_XPU_USE_SAMPLER_KERNEL="0"', dockerfile)

        # Issue #7: native ESIMD SYCL host pass must select icx/icpx rather than GCC c++
        self.assertIn("CC=icx CXX=icpx", dockerfile)
        self.assertIn("CC=icx CXX=icpx", build_sh)
        self.assertIn('os.environ["CXX"] = "icpx"', root_setup)
        self.assertIn('os.environ["CC"] = "icx"', root_setup)
        self.assertLess(
            root_setup.index('os.environ["CXX"] = "icpx"'),
            root_setup.index("from torch.utils.cpp_extension import"),
        )

        # Issue #9: build verification must import vllm_xpu_kernels._xpu_C before checking is_dg2
        self.assertIn("vllm_xpu_kernels._xpu_C", dockerfile)
        self.assertLess(
            dockerfile.index("vllm_xpu_kernels._xpu_C"),
            dockerfile.index("hasattr(torch.ops._xpu_C"),
        )
        self.assertIn("vllm_xpu_kernels._xpu_C", build_sh)
        self.assertLess(
            build_sh.index("vllm_xpu_kernels._xpu_C"),
            build_sh.index("hasattr(torch.ops._xpu_C"),
        )

        # Issue #10: vllm/platforms/xpu.py patch also clamps free VRAM using memory_reserved/allocated
        vllm_patch_0002 = (
            ROOT_DIR / "patches" / "vllm" / "0002-a7x0-memory-allreduce-and-linear.patch"
        ).read_text(encoding="utf-8")
        self.assertIn("memory_reserved", vllm_patch_0002)
        self.assertIn("memory_allocated", vllm_patch_0002)
        self.assertIn("native_total - torch_used", vllm_patch_0002)

        # Issue #11: optional host-resident PLE patch for 5.25 GiB Gemma 4 E4B PLE on 8 GiB Arc A750
        vllm_patch_0006 = (
            ROOT_DIR / "patches" / "vllm" / "0006-a7x0-host-resident-ple.patch"
        )
        self.assertTrue(vllm_patch_0006.is_file())
        p0006_txt = vllm_patch_0006.read_text(encoding="utf-8")
        self.assertIn("embed_tokens_per_layer", p0006_txt)
        self.assertIn("build_host_resident_embedding_method", p0006_txt)

        # Issue #12: DG2 64 KiB SLM guard and 512-head narrow-tile Triton launch clamp
        vllm_patch_0001 = (
            ROOT_DIR / "patches" / "vllm" / "0001-a7x0-triton-td-and-moe-guard.patch"
        ).read_text(encoding="utf-8")
        vllm_patch_0003 = (
            ROOT_DIR / "patches" / "vllm" / "0003-a7x0-triton-grf-configs.patch"
        ).read_text(encoding="utf-8")
        self.assertIn("_dg2_slm_error", vllm_patch_0001)
        self.assertIn("validate_configuration", vllm_patch_0001)
        self.assertIn("65536", vllm_patch_0001)
        self.assertIn("_DG2_MAX_SLM_BYTES = 65536", vllm_patch_0003)
        self.assertIn("0x56A0", vllm_patch_0003)
        self.assertIn("block_m_hint=BLOCK_M", vllm_patch_0003)

        # Issue #13: DG2 long-prefill query sub-chunking + i915 timeout diagnostics
        self.assertIn("maybe_run_dg2_chunked_unified_attention", vllm_patch_0003)
        self.assertIn("_DG2_CHUNK_TLS", vllm_patch_0003)
        host_check_sh = (ROOT_DIR / "scripts" / "check_host_a7x0.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("preempt_timeout_ms", host_check_sh)
        self.assertIn("heartbeat_interval_ms", host_check_sh)

        # Issue #3: FindoneDNN.cmake + setup.py honor vendored third_party/oneDNN offline
        xk_patch_0003 = (
            ROOT_DIR
            / "patches"
            / "vllm-xpu-kernels"
            / "0003-offline-vendored-onednn-source-override.patch"
        )
        self.assertTrue(xk_patch_0003.is_file())
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            find_dst = tmp_root / "cmake" / "Modules" / "FindoneDNN.cmake"
            find_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                ROOT_DIR
                / "third_party"
                / "vllm-xpu-kernels"
                / "cmake"
                / "Modules"
                / "FindoneDNN.cmake",
                find_dst,
            )
            setup_dst = tmp_root / "setup.py"
            shutil.copy2(
                ROOT_DIR / "third_party" / "vllm-xpu-kernels" / "setup.py",
                setup_dst,
            )
            for p_name in (
                "0002-dg2-setup-extension-gating.patch",
                "0003-offline-vendored-onednn-source-override.patch",
            ):
                p_res = subprocess.run(
                    ["patch", "-d", str(tmp_root), "-p1", "--forward"],
                    input=(
                        ROOT_DIR / "patches" / "vllm-xpu-kernels" / p_name
                    ).read_text(encoding="utf-8"),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_res.returncode, 0, msg=p_res.stdout + p_res.stderr)

            cmake_bin = shutil.which("cmake")
            if cmake_bin:
                # Non-compiling FetchContent resolution check using patched FindoneDNN logic
                patched_find = find_dst.read_text(encoding="utf-8")
                extract_end = patched_find.index("set(DNNL_ENABLE_PRIMITIVE_CACHE")
                fc_block = patched_find[:extract_end].replace(
                    "if(NOT ONEDNN_FOUND)\n", ""
                )
                probe_src = tmp_root / "cmake_probe_src"
                probe_bld = tmp_root / "cmake_probe_bld"
                probe_src.mkdir()
                (probe_src / "CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 3.25)\n"
                    "project(onednn_fc_probe NONE)\n"
                    'set(ONEDNN_GIT_REPO "https://invalid.example.invalid/never_clone.git" CACHE STRING "")\n'
                    'set(ONEDNN_GIT_TAG "0e2a5bfeef1bfbffc3137464606540233086ce9b" CACHE STRING "")\n'
                    + fc_block
                    + "\nFetchContent_Populate(oneDNN)\n"
                    + 'message(STATUS "RESOLVED_ONEDNN_SOURCE_DIR=${onednn_SOURCE_DIR}")\n',
                    encoding="utf-8",
                )
                vendored_onednn = (ROOT_DIR / "third_party" / "oneDNN").resolve()
                env = os.environ.copy()
                env["FETCHCONTENT_SOURCE_DIR_ONEDNN"] = str(vendored_onednn)
                cmake_res = subprocess.run(
                    [cmake_bin, "-S", str(probe_src), "-B", str(probe_bld)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    cmake_res.returncode,
                    0,
                    msg=cmake_res.stdout + "\n" + cmake_res.stderr,
                )
                self.assertIn(
                    f"RESOLVED_ONEDNN_SOURCE_DIR={vendored_onednn}",
                    cmake_res.stdout,
                )


if __name__ == "__main__":
    unittest.main()
