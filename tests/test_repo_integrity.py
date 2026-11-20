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
            "csrc/utils.h",
            "csrc/xpu/ops.h",
            "csrc/xpu/utils.cpp",
            "csrc/xpu/torch_bindings.cpp",
            "setup.py",
        ]
        xk_patches = sorted(
            (ROOT_DIR / "patches" / "vllm-xpu-kernels").glob("*.patch")
        )
        self.assertGreaterEqual(len(xk_patches), 2)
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
            self.assertIn("is_xe_hpg_arch", (xk_root / "csrc" / "xpu" / "torch_bindings.cpp").read_text(encoding="utf-8"))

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


if __name__ == "__main__":
    unittest.main()
