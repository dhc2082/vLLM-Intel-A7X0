#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Serving & latency benchmark plan generator / runner for Intel Arc A7X0."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))


@dataclass(frozen=True)
class ServingBenchPlan:
    profile: str
    model: str
    env: dict[str, str]
    command: list[str]
    notes: list[str]


def build_serving_plan(
    *,
    model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    profile: str = "auto",
    num_hidden_layers: int = 28,
    input_len: int = 512,
    output_len: int = 128,
    num_prompts: int = 32,
    use_custom_attn: bool = False,
) -> ServingBenchPlan:
    """Build topology-aware environment and `vllm bench latency` command."""
    env: dict[str, str] = {
        "VLLM_TRITON_USE_TD": "0",
        "VLLM_XPU_USE_SAMPLER_KERNEL": "0",
        "VLLM_XPU_FORCE_N_CONTIG_WEIGHT": "0",
        "VLLM_A7X0_USE_CUSTOM_ATTN": "1" if use_custom_attn else "0",
    }
    notes: list[str] = []

    resolved_profile = profile
    if profile == "auto":
        try:
            from vllm_intel_a7x0.device_detect import get_a7x0_topology_info

            topo = get_a7x0_topology_info()
            if len(topo.devices) <= 1:
                resolved_profile = (
                    "single-a750"
                    if topo.min_memory_bytes and topo.min_memory_bytes <= 9 * (1024**3)
                    else "single-a770"
                )
            elif topo.is_homogeneous:
                resolved_profile = "dual-tp2"
            else:
                resolved_profile = "mixed-pp2"
        except Exception:
            resolved_profile = "single-a770"

    cmd = [
        "vllm",
        "bench",
        "latency",
        "--model",
        model,
        "--dtype",
        "float16",
        "--attention-backend",
        "TRITON_ATTN",
        "--input-len",
        str(input_len),
        "--output-len",
        str(output_len),
        "--num-iters",
        str(min(10, max(3, num_prompts // 4))),
    ]

    if resolved_profile == "single-a750":
        cmd.extend(["--max-model-len", "4096", "--gpu-memory-utilization", "0.90"])
        notes.append("Arc A750 (8GB / 28 Xe-cores): capped max_model_len=4096.")
    elif resolved_profile == "single-a770":
        cmd.extend(["--max-model-len", "8192", "--gpu-memory-utilization", "0.92"])
        notes.append("Arc A770 (16GB / 32 Xe-cores): single-card configuration.")
    elif resolved_profile == "dual-tp2":
        env["ZE_ENABLE_PCI_ID_ORDERING"] = "1"
        env["CCL_ATL_TRANSPORT"] = "ofi"
        cmd.extend(
            [
                "--tensor-parallel-size",
                "2",
                "--max-model-len",
                "8192",
                "--gpu-memory-utilization",
                "0.92",
            ]
        )
        notes.append("Homogeneous dual A7X0 Tensor Parallel TP=2.")
    elif resolved_profile == "mixed-pp2":
        try:
            from vllm_intel_a7x0.device_detect import A7X0DeviceInfo
            from vllm_intel_a7x0.multi_gpu import compute_heterogeneous_pp_partition

            sim_devs = [
                A7X0DeviceInfo(0, "Arc A770", "A770-16G", 32, 512, 16 * (1024**3)),
                A7X0DeviceInfo(1, "Arc A750", "A750-8G", 28, 448, 8 * (1024**3)),
            ]
            partition = compute_heterogeneous_pp_partition(num_hidden_layers, sim_devs)
        except ImportError:
            # Pure-Python fallback when PyTorch is absent (e.g. CPU CI runner)
            avail = [16.0 - 1.5, 8.0 - 1.5]
            tot_a = sum(avail)
            eff = float(num_hidden_layers) + 4.0
            d0 = max(0.0, eff * (avail[0] / tot_a) - 3.0)
            d1 = max(0.0, eff * (avail[1] / tot_a) - 3.0)
            rem = max(0, num_hidden_layers - 2)
            l0 = 1 + (round(rem * (d0 / (d0 + d1))) if (d0 + d1) > 0 else rem // 2)
            l1 = num_hidden_layers - l0
            partition = f"{l0},{l1}"

        env["VLLM_PP_LAYER_PARTITION"] = partition
        env["ZE_ENABLE_PCI_ID_ORDERING"] = "1"
        env["CCL_ATL_TRANSPORT"] = "ofi"
        env["CCL_ZE_IPC_EXCHANGE"] = "sockets"
        cmd.extend(
            [
                "--pipeline-parallel-size",
                "2",
                "--tensor-parallel-size",
                "1",
                "--max-model-len",
                "4096",
                "--gpu-memory-utilization",
                "0.90",
            ]
        )
        notes.append(
            f"Mixed A770 (16GB) + A750 (8GB) PP=2 with VLLM_PP_LAYER_PARTITION={partition}."
        )
    else:
        raise ValueError(f"Unknown serving profile: {resolved_profile}")

    return ServingBenchPlan(
        profile=resolved_profile,
        model=model,
        env=env,
        command=cmd,
        notes=notes,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument(
        "--profile",
        choices=["auto", "single-a770", "single-a750", "dual-tp2", "mixed-pp2"],
        default="auto",
    )
    parser.add_argument("--num-hidden-layers", type=int, default=28)
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--use-custom-attn", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without executing.")
    parser.add_argument("--execute", action="store_true", help="Execute `vllm bench latency`.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    plan = build_serving_plan(
        model=args.model,
        profile=args.profile,
        num_hidden_layers=args.num_hidden_layers,
        input_len=args.input_len,
        output_len=args.output_len,
        use_custom_attn=args.use_custom_attn,
    )

    if not args.execute:
        if args.json:
            print(json.dumps(asdict(plan), indent=2))
        else:
            env_prefix = " ".join(f"{k}={v}" for k, v in plan.env.items())
            print(f"# Profile: {plan.profile}")
            for n in plan.notes:
                print(f"# Note   : {n}")
            print(f"{env_prefix} {' '.join(plan.command)}")
        return 0

    merged_env = os.environ.copy()
    merged_env.update(plan.env)
    proc = subprocess.run(plan.command, env=merged_env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
