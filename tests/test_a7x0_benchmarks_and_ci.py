# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 6: benchmarks, host check script, CI workflow, and docs whitelist."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]


class TestA7X0BenchmarksAndCI(unittest.TestCase):
    def test_kernel_benchmark_simulate_mode_for_a770_and_a750(self) -> None:
        for sku, expected_peak in (("A770", 560.0), ("A750", 512.0)):
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT_DIR / "benchmarks" / "bench_a7x0_kernels.py"),
                    "--simulate",
                    "--sku",
                    sku,
                    "--json",
                ],
                cwd=ROOT_DIR,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            payload = json.loads(res.stdout)
            self.assertEqual(payload["sku"], sku)
            self.assertEqual(payload["peak_bandwidth_gbps"], expected_peak)
            kernels = [r["kernel"] for r in payload["results"]]
            self.assertIn("esimd_gemv_fp16", kernels)
            self.assertIn("esimd_gemv_w4a16", kernels)
            self.assertIn("esimd_fused_add_rmsnorm", kernels)
            self.assertIn("paged_attn_decode", kernels)
            for row in payload["results"]:
                self.assertGreater(row["bytes_transferred"], 0)
                self.assertGreater(row["theoretical_min_us"], 0.0)
                self.assertEqual(row["mode"], "simulated")

    def test_serving_benchmark_mixed_pp2_and_tp2_dry_run(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT_DIR / "benchmarks" / "bench_a7x0_serving.py"),
                "--profile",
                "mixed-pp2",
                "--num-hidden-layers",
                "32",
                "--dry-run",
                "--json",
            ],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        plan = json.loads(res.stdout)
        self.assertEqual(plan["profile"], "mixed-pp2")
        self.assertEqual(plan["env"]["VLLM_TRITON_USE_TD"], "0")
        self.assertEqual(plan["env"]["CCL_ZE_IPC_EXCHANGE"], "sockets")
        part = [int(x) for x in plan["env"]["VLLM_PP_LAYER_PARTITION"].split(",")]
        self.assertEqual(sum(part), 32)
        self.assertGreater(part[0], part[1])
        self.assertIn("--pipeline-parallel-size", plan["command"])

    def test_host_check_script_syntax_and_non_compiling(self) -> None:
        host_script = ROOT_DIR / "scripts" / "check_host_a7x0.sh"
        self.assertTrue(host_script.is_file())
        syn = subprocess.run(
            ["bash", "-n", str(host_script)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syn.returncode, 0, msg=syn.stderr)
        text = host_script.read_text(encoding="utf-8")
        for forbidden in ("cmake --build", "setup.py build_ext", "pip wheel"):
            self.assertNotIn(forbidden, text)

    def test_ci_workflow_and_gitignore_whitelist(self) -> None:
        ci_file = ROOT_DIR / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_file.is_file())
        ci_text = ci_file.read_text(encoding="utf-8")
        for required_step in (
            "verify_monorepo.py",
            "apply_patches.sh --check",
            "unittest discover -s tests",
            "bench_a7x0_kernels.py --simulate",
        ):
            self.assertIn(required_step, ci_text)

        docs_file = ROOT_DIR / "docs" / "ARCHITECTURE_ZH.md"
        self.assertTrue(docs_file.is_file())

        # Verify gitignore whitelist does NOT ignore newly added dirs
        for rel in (
            "benchmarks/bench_a7x0_kernels.py",
            "benchmarks/bench_a7x0_serving.py",
            ".github/workflows/ci.yml",
            "docs/ARCHITECTURE_ZH.md",
            "scripts/check_host_a7x0.sh",
        ):
            chk = subprocess.run(
                ["git", "check-ignore", "-q", rel],
                cwd=ROOT_DIR,
                check=False,
            )
            self.assertNotEqual(
                chk.returncode, 0, msg=f"{rel} unexpectedly ignored by .gitignore"
            )


if __name__ == "__main__":
    unittest.main()
