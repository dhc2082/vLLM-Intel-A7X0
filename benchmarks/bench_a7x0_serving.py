#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Serving & latency benchmark plan generator / runner for Intel Arc A7X0."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shlex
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

    detected_topo = None
    resolved_profile = profile
    if profile == "auto":
        try:
            from vllm_intel_a7x0.device_detect import get_a7x0_topology_info

            detected_topo = get_a7x0_topology_info()
            if len(detected_topo.devices) <= 1:
                resolved_profile = (
                    "single-a750"
                    if detected_topo.min_memory_bytes
                    and detected_topo.min_memory_bytes <= 9 * (1024**3)
                    else "single-a770"
                )
            elif detected_topo.is_homogeneous:
                resolved_profile = "dual-tp2"
            else:
                resolved_profile = "mixed-pp2"
        except Exception:
            detected_topo = None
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
        max_len = max(4096, input_len + output_len)
        cmd.extend(["--max-model-len", str(max_len), "--gpu-memory-utilization", "0.90"])
        notes.append(f"Arc A750 (8GB / 28 Xe-cores): max_model_len={max_len}.")
    elif resolved_profile == "single-a770":
        max_len = max(8192, input_len + output_len)
        cmd.extend(["--max-model-len", str(max_len), "--gpu-memory-utilization", "0.92"])
        notes.append(f"Arc A770 (16GB / 32 Xe-cores): max_model_len={max_len}.")
    elif resolved_profile == "dual-tp2":
        tp_size = (
            len(detected_topo.devices)
            if detected_topo is not None and len(detected_topo.devices) >= 2
            else 2
        )
        is_8g = bool(
            detected_topo is not None
            and detected_topo.min_memory_bytes
            and detected_topo.min_memory_bytes <= 9 * (1024**3)
        )
        max_len = max(4096 if is_8g else 8192, input_len + output_len)
        gpu_util = "0.90" if is_8g else "0.92"
        env["ZE_ENABLE_PCI_ID_ORDERING"] = "1"
        env["CCL_ATL_TRANSPORT"] = "ofi"
        env["CCL_ZE_ENABLE"] = "1"
        cmd.extend(
            [
                "--tensor-parallel-size",
                str(tp_size),
                "--max-model-len",
                str(max_len),
                "--gpu-memory-utilization",
                gpu_util,
            ]
        )
        notes.append(
            f"Homogeneous {tp_size}x A7X0 Tensor Parallel TP={tp_size} (max_model_len={max_len})."
        )
    elif resolved_profile == "mixed-pp2":
        from vllm_intel_a7x0.device_detect import A7X0DeviceInfo, get_a7x0_topology_info
        from vllm_intel_a7x0.multi_gpu import compute_heterogeneous_pp_partition

        topo_for_pp = detected_topo
        if topo_for_pp is None:
            try:
                topo_for_pp = get_a7x0_topology_info()
            except Exception:
                topo_for_pp = None

        if (
            topo_for_pp is not None
            and len(topo_for_pp.devices) >= 2
            and not topo_for_pp.is_homogeneous
        ):
            pp_devs = list(topo_for_pp.devices)
        else:
            pp_devs = [
                A7X0DeviceInfo(0, "Arc A770", "A770-16G", 32, 512, 16 * (1024**3)),
                A7X0DeviceInfo(1, "Arc A750", "A750-8G", 28, 448, 8 * (1024**3)),
            ]

        pp_size = len(pp_devs)
        partition = compute_heterogeneous_pp_partition(num_hidden_layers, pp_devs)
        max_len = max(4096, input_len + output_len)

        env["VLLM_PP_LAYER_PARTITION"] = partition
        env["ZE_ENABLE_PCI_ID_ORDERING"] = "1"
        env["CCL_ATL_TRANSPORT"] = "ofi"
        env["CCL_ZE_ENABLE"] = "1"
        env["CCL_ZE_IPC_EXCHANGE"] = "sockets"
        cmd.extend(
            [
                "--pipeline-parallel-size",
                str(pp_size),
                "--tensor-parallel-size",
                "1",
                "--max-model-len",
                str(max_len),
                "--gpu-memory-utilization",
                "0.90",
            ]
        )
        notes.append(
            f"Mixed A7X0 PP={pp_size} with VLLM_PP_LAYER_PARTITION={partition} (max_model_len={max_len})."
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
            env_prefix = " ".join(
                f"{k}={shlex.quote(v)}" for k, v in plan.env.items()
            )
            cmd_str = " ".join(shlex.quote(arg) for arg in plan.command)
            print(f"# Profile: {plan.profile}")
            for n in plan.notes:
                print(f"# Note   : {n}")
            print(f"{env_prefix} {cmd_str}")
        return 0

    merged_env = os.environ.copy()
    merged_env.update(plan.env)
    proc = subprocess.run(plan.command, env=merged_env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
