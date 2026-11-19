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
        for py_dir in (ROOT_DIR / "python", ROOT_DIR / "scripts", ROOT_DIR / "tests"):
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
            "vllm/v1/attention/backends/triton_attn.py",
            "vllm/model_executor/layers/fused_moe/utils.py",
            "vllm/model_executor/layers/fused_moe/experts/xpu_moe.py",
            "vllm/model_executor/layers/fused_moe/oracle/unquantized.py",
            "vllm/model_executor/layers/fused_moe/oracle/int_wna16.py",
            "vllm/platforms/xpu.py",
            "vllm/distributed/parallel_state.py",
            "vllm/model_executor/layers/utils.py",
            "vllm/model_executor/kernels/linear/mixed_precision/xpu.py",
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


if __name__ == "__main__":
    unittest.main()
