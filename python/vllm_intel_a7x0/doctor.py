"""Diagnostic and launch-flag recommendation CLI for Intel Arc A770 / A750."""

from __future__ import annotations

import json
import os
from typing import Any

import torch

from .device_detect import A7X0TopologyInfo, get_a7x0_topology_info


def build_recommended_serve_args(
    topology: A7X0TopologyInfo,
    model: str = "<YOUR_HF_OR_LOCAL_MODEL>",
) -> list[str]:
    """Build safe and performant vllm serve CLI flags for detected A7X0 GPUs."""
    args = [
        "vllm",
        "serve",
        model,
        "--dtype",
        "float16",
        "--attention-backend",
        "TRITON_ATTN",
    ]
    n_devs = len(topology.devices)
    if n_devs <= 1:
        if topology.min_memory_bytes and topology.min_memory_bytes <= 9 * (1024**3):
            args.extend(["--max-model-len", "4096", "--gpu-memory-utilization", "0.90"])
        else:
            args.extend(["--max-model-len", "8192", "--gpu-memory-utilization", "0.92"])
    elif topology.is_homogeneous:
        args.extend(
            [
                "--tensor-parallel-size",
                str(n_devs),
                "--max-model-len",
                "8192",
                "--gpu-memory-utilization",
                "0.92",
            ]
        )
    else:
        # Mixed A770 (16GB) + A750 (8GB): recommend Pipeline Parallelism to avoid
        # capping both cards at 8GB per TP rank.
        args.extend(
            [
                "--pipeline-parallel-size",
                str(n_devs),
                "--tensor-parallel-size",
                "1",
                "--max-model-len",
                "4096",
                "--gpu-memory-utilization",
                "0.90",
            ]
        )
    return args


def diagnose_a7x0_environment() -> dict[str, Any]:
    topology = get_a7x0_topology_info()
    native_loaded = hasattr(torch.ops, "_a7x0_C")
    if not native_loaded:
        try:
            import vllm_intel_a7x0._a7x0_C  # noqa: F401

            native_loaded = True
        except ImportError:
            native_loaded = False

    return {
        "xpu_available": hasattr(torch, "xpu") and bool(torch.xpu.is_available()),
        "device_count": len(topology.devices),
        "is_homogeneous": topology.is_homogeneous,
        "recommended_parallelism": topology.recommended_parallelism,
        "min_memory_gib": round(topology.min_memory_bytes / (1024**3), 2),
        "total_memory_gib": round(topology.total_memory_bytes / (1024**3), 2),
        "native_a7x0_c_loaded": native_loaded,
        "env": {
            "VLLM_TRITON_USE_TD": os.environ.get("VLLM_TRITON_USE_TD", "<auto->0>"),
            "VLLM_XPU_USE_SAMPLER_KERNEL": os.environ.get(
                "VLLM_XPU_USE_SAMPLER_KERNEL", "<auto->0>"
            ),
            "ZE_AFFINITY_MASK": os.environ.get("ZE_AFFINITY_MASK", "<unset>"),
        },
        "devices": [
            {
                "id": d.device_id,
                "name": d.name,
                "sku": d.sku,
                "xe_cores": d.xe_cores,
                "max_compute_units": d.max_compute_units,
                "vram_gib": round(d.total_memory_gib, 2),
            }
            for d in topology.devices
        ],
        "warnings": list(topology.warnings),
        "recommended_command": " ".join(build_recommended_serve_args(topology)),
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    lines = [
        "=== vLLM-Intel-A7X0 Environment Diagnostics ===",
        f"XPU Available       : {report['xpu_available']}",
        f"Device Count        : {report['device_count']}",
        f"Homogeneous         : {report['is_homogeneous']}",
        f"Min / Total VRAM    : {report['min_memory_gib']} GiB / {report['total_memory_gib']} GiB",
        f"Parallelism Hint    : {report['recommended_parallelism']}",
        f"Native _a7x0_C      : {report['native_a7x0_c_loaded']}",
        "Devices:",
    ]
    if not report["devices"]:
        lines.append("  (none)")
    else:
        for d in report["devices"]:
            lines.append(
                f"  - xpu:{d['id']} | {d['sku']} | {d['xe_cores']} Xe-cores "
                f"({d['max_compute_units']} XVE) | {d['vram_gib']} GiB | {d['name']}"
            )
    if report["warnings"]:
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  ! {w}")
    lines.append(f"Recommended Command : {report['recommended_command']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    report = diagnose_a7x0_environment()
    if argv and "--json" in argv:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_doctor_report(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))
