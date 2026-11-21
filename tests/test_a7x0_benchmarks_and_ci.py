# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 6: benchmarks, host check script, CI workflow, and docs whitelist."""

from __future__ import annotations

from io import BytesIO
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))
import bench_a7x0_gemma as gemma
from bench_a7x0_kernels import _measure_xpu_kernel


class TestA7X0BenchmarksAndCI(unittest.TestCase):
    def test_rmsnorm_resets_are_outside_both_timing_intervals(self) -> None:
        log = []
        stream = SimpleNamespace(synchronize=lambda: log.append("sync"))
        def event(enable_timing):
            self.assertTrue(enable_timing)
            return SimpleNamespace(record=lambda _: log.append("event"), synchronize=stream.synchronize,
                                   elapsed_time=lambda _: 0.01)
        torch = SimpleNamespace(xpu=SimpleNamespace(current_stream=lambda: stream, Event=event))
        def clock():
            log.append("clock")
            return 1000 * len(log)
        with patch("bench_a7x0_kernels.time.perf_counter_ns", side_effect=clock):
            wall, host, device = _measure_xpu_kernel(
                lambda: log.append("op"), 0, 1, torch, lambda: log.append("reset")
            )
        self.assertEqual(log, ["sync", "reset", "sync", "clock", "op", "clock", "sync", "clock",
                               "reset", "event", "op", "event", "sync"])
        self.assertEqual((wall, host, device), (4, 2, 10))

    def test_worker_trace_keeps_native_and_fallback_shapes(self) -> None:
        events = [{"name": op, "cat": "cpu_op", "args": {"Input Dims": [[1, 2560]]}}
                  for op in ("_a7x0_C::esimd_rmsnorm", "aten::linear", "aten::linear")]
        events[0]["args"]["External id"] = 42
        events.extend({"name": "EsimdRmsNormKernel", "cat": "kernel", "dur": duration,
                       "args": {"External id": 42}} for duration in (3, 5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker.json.gz"
            with gzip.open(path, "wt") as f:
                json.dump({"traceEvents": events}, f)
            routes = gemma.trace_routes(path)
        self.assertEqual(routes["operators"][0], {"operator": "aten::linear", "calls": 2,
                                                  "input_shapes": [[1, 2560]]})
        self.assertEqual(routes["operators"][1]["median_device_kernel_sum_us"], 8)
        self.assertEqual(routes["operators"][1]["calls_with_device_time"], 1)
        self.assertEqual(routes["device_kernels"][0]["median_us"], 4)

    def test_gemma_stream_uses_content_times_and_usage(self) -> None:
        chunks = [
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}',
            b'data: {"choices":[{"delta":{"content":"A"}}]}',
            b'data: {"choices":[{"delta":{"content":" B"}}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":64}}',
            b'data: [DONE]',
        ]
        result = gemma.read_stream(chunks, 10, iter([10.5, 12]).__next__)
        self.assertEqual(result["ttft_ms"], 500)
        self.assertEqual(result["generation_tps"], 42)
        for invalid in [chunks[:-1], chunks[:3] + chunks[-1:],
                        [line.replace(b'"completion_tokens":64', b'"completion_tokens":63')
                         for line in chunks]]:
            with self.assertRaises(ValueError):
                gemma.read_stream(invalid, 10, iter([10.5, 12]).__next__)

        with patch.object(gemma, "post", side_effect=lambda *_: BytesIO(b"\n".join(chunks))):
            results = gemma.benchmark("http://localhost", "gemma")
            single = gemma.benchmark("http://localhost", "gemma", (1,))
        self.assertEqual([r["concurrency"] for r in single], [1])
        for concurrency, result in zip((1, 10), results):
            self.assertTrue(result["valid"])
            self.assertGreater(result["total_output_tps_median"], 0)
            self.assertEqual(len(result["rounds"]), 3)
            self.assertTrue(all(len(r["requests"]) == concurrency for r in result["rounds"]))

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
