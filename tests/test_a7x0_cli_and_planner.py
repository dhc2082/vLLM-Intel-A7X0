# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 8: `vllm-a7x0` unified CLI, capacity planner & torchless execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))


class TestA7X0CliAndPlanner(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT_DIR / "python")
        return subprocess.run(
            [sys.executable, "-B", "-m", "vllm_intel_a7x0.cli", *args],
            cwd=ROOT_DIR,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_plan_for_single_a750_vs_mixed_a770_a750_and_dual_a770(self) -> None:
        # 14B W4A16 on single 8GB A750 exceeds single card VRAM
        res_small = self._run_cli(
            "plan", "--params-b", "14", "--quant", "w4a16", "--layers", "48",
            "--sku", "A750-8G", "--json",
        )
        self.assertEqual(res_small.returncode, 0, msg=res_small.stderr)
        p_small = json.loads(res_small.stdout)
        self.assertFalse(p_small["fits"])
        self.assertEqual(p_small["parallelism_mode"], "single")

        # 14B W4A16 on mixed A770-16G + A750-8G fits via asymmetric PP=2
        res_mixed = self._run_cli(
            "plan", "--params-b", "14", "--quant", "w4a16", "--layers", "48",
            "--sku", "A770-16G+A750-8G", "--context-len", "4096", "--json",
        )
        self.assertEqual(res_mixed.returncode, 0, msg=res_mixed.stderr)
        p_mixed = json.loads(res_mixed.stdout)
        self.assertTrue(p_mixed["fits"])
        self.assertEqual(p_mixed["parallelism_mode"], "PP=2")
        self.assertIsNotNone(p_mixed["pp_partition"])
        counts = [int(x) for x in p_mixed["pp_partition"].split(",")]
        self.assertEqual(sum(counts), 48)
        self.assertGreater(counts[0], counts[1])
        self.assertGreater(p_mixed["max_kv_tokens"], 4096)

        # Dual A770 16GB uses TP=2 for homogeneous cards
        res_tp = self._run_cli(
            "plan", "--params-b", "32", "--quant", "w4a16", "--layers", "64",
            "--sku", "2xA770-16G", "--json",
        )
        self.assertEqual(res_tp.returncode, 0, msg=res_tp.stderr)
        p_tp = json.loads(res_tp.stdout)
        self.assertEqual(p_tp["parallelism_mode"], "TP=2")
        self.assertIsNone(p_tp["pp_partition"])
        self.assertTrue(p_tp["fits"])

    def test_serve_dry_run_injects_dg2_env_and_pp_partition(self) -> None:
        res = self._run_cli(
            "serve", "Qwen/Qwen2.5-14B-Instruct-AWQ",
            "--sku", "A770-16G+A750-8G", "--layers", "48",
            "--use-custom-attn", "--dry-run", "--json",
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        payload = json.loads(res.stdout)
        env = payload["env"]
        cmd = payload["command"]

        self.assertEqual(env["VLLM_TRITON_USE_TD"], "0")
        self.assertEqual(env["VLLM_XPU_USE_SAMPLER_KERNEL"], "0")
        self.assertEqual(env["VLLM_A7X0_ENABLE_XPU_GRAPH"], "0")
        self.assertEqual(env["VLLM_A7X0_USE_CUSTOM_ATTN"], "1")
        self.assertIn("VLLM_PP_LAYER_PARTITION", env)
        counts = [int(x) for x in env["VLLM_PP_LAYER_PARTITION"].split(",")]
        self.assertEqual(sum(counts), 48)
        self.assertGreater(counts[0], counts[1])
        self.assertIn("--dtype", cmd)
        self.assertIn("float16", cmd)
        self.assertIn("--pipeline-parallel-size", cmd)

    def test_doctor_works_even_without_torch_installed(self) -> None:
        res = self._run_cli("doctor", "--json")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        doc = json.loads(res.stdout)
        self.assertIn("xpu_available", doc)
        self.assertIn("all_rebar_enabled", doc)
        self.assertIn("recommended_command", doc)


if __name__ == "__main__":
    unittest.main()
