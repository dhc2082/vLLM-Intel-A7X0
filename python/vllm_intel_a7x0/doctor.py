"""Diagnostic and launch-flag recommendation CLI for Intel Arc A770 / A750."""

from __future__ import annotations

import json
import os
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - allow torchless host diagnostics
    torch = None  # type: ignore[assignment]

from .device_detect import A7X0TopologyInfo, get_a7x0_topology_info
from .multi_gpu import (
    compute_heterogeneous_pp_partition,
    configure_oneccl_for_a7x0,
    probe_pcie_rebar_and_driver,
)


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
        if topology.min_memory_bytes and topology.min_memory_bytes <= 9 * (1024**3):
            max_len, gpu_util = "4096", "0.90"
        else:
            max_len, gpu_util = "8192", "0.92"
        args.extend(
            [
                "--tensor-parallel-size",
                str(n_devs),
                "--max-model-len",
                max_len,
                "--gpu-memory-utilization",
                gpu_util,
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


def diagnose_a7x0_environment(sysfs_root: str = "/sys") -> dict[str, Any]:
    topology = get_a7x0_topology_info()
    pci_health = probe_pcie_rebar_and_driver(sysfs_root=sysfs_root)
    n_devs = len(topology.devices)
    oneccl_env = configure_oneccl_for_a7x0(n_devs, pci_health=pci_health, apply_env=False)

    pp_partition_examples: dict[str, str] = {}
    if n_devs >= 2:
        for layers in (28, 32, 36, 64):
            pp_partition_examples[f"{layers}_layers"] = compute_heterogeneous_pp_partition(
                layers, topology
            )

    native_loaded = torch is not None and hasattr(torch, "ops") and hasattr(torch.ops, "_a7x0_C")
    if not native_loaded and torch is not None:
        try:
            import vllm_intel_a7x0._a7x0_C  # noqa: F401

            native_loaded = True
        except ImportError:
            native_loaded = False

    all_warnings = list(topology.warnings) + list(pci_health.warnings)

    return {
        "xpu_available": torch is not None and hasattr(torch, "xpu") and bool(torch.xpu.is_available()),
        "device_count": n_devs,
        "is_homogeneous": topology.is_homogeneous,
        "recommended_parallelism": topology.recommended_parallelism,
        "min_memory_gib": round(topology.min_memory_bytes / (1024**3), 2),
        "total_memory_gib": round(topology.total_memory_bytes / (1024**3), 2),
        "native_a7x0_c_loaded": native_loaded,
        "xpu_graph_enabled": os.environ.get("VLLM_A7X0_ENABLE_XPU_GRAPH", "0") == "1",
        "pcie_drivers": list(pci_health.drivers),
        "all_rebar_enabled": pci_health.all_rebar_enabled,
        "pcie_devices": [
            {
                "bdf": p.pci_bdf,
                "device_id": p.device_id,
                "sku_hint": p.sku_hint,
                "driver": p.kernel_driver,
                "lmem_bar_gib": round(p.lmem_bar_bytes / (1024**3), 2),
                "rebar_enabled": p.rebar_enabled,
                "link": f"{p.link_speed} x{p.link_width}",
                "preempt_timeout_ms": p.preempt_timeout_ms,
                "heartbeat_interval_ms": p.heartbeat_interval_ms,
            }
            for p in pci_health.devices
        ],
        "pp_partition_examples": pp_partition_examples,
        "recommended_oneccl_env": oneccl_env,
        "env": {
            "VLLM_TRITON_USE_TD": os.environ.get("VLLM_TRITON_USE_TD", "<auto->0>"),
            "VLLM_XPU_USE_SAMPLER_KERNEL": os.environ.get(
                "VLLM_XPU_USE_SAMPLER_KERNEL", "<auto->0>"
            ),
            "VLLM_XPU_FORCE_N_CONTIG_WEIGHT": os.environ.get(
                "VLLM_XPU_FORCE_N_CONTIG_WEIGHT", "<auto->0>"
            ),
            "VLLM_A7X0_ENABLE_XPU_GRAPH": os.environ.get(
                "VLLM_A7X0_ENABLE_XPU_GRAPH", "<auto->0>"
            ),
            "VLLM_A7X0_CPU_PLE": os.environ.get("VLLM_A7X0_CPU_PLE", "<auto>"),
            "VLLM_A7X0_TRITON_PREFILL_CHUNK_Q": os.environ.get(
                "VLLM_A7X0_TRITON_PREFILL_CHUNK_Q", "<auto>"
            ),
            "VLLM_A7X0_I915_MAX_BATCHED_TOKENS": os.environ.get(
                "VLLM_A7X0_I915_MAX_BATCHED_TOKENS", "<auto>"
            ),
            "VLLM_PP_LAYER_PARTITION": os.environ.get(
                "VLLM_PP_LAYER_PARTITION", "<auto-on-mixed-pp>"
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
        "warnings": all_warnings,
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
        f"XPU Graph Guard     : {'OPTED-IN (experimental)' if report.get('xpu_graph_enabled') else 'DISABLED (DG2 safe default)'}",
        f"ReBAR All Enabled   : {report.get('all_rebar_enabled', True)} (drivers={report.get('pcie_drivers', [])})",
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
    if report.get("pcie_devices"):
        lines.append("PCIe / KMD Devices:")
        for p in report["pcie_devices"]:
            timeout_note = ""
            if p.get("preempt_timeout_ms") is not None or p.get("heartbeat_interval_ms") is not None:
                timeout_note = (
                    f" | preempt={p.get('preempt_timeout_ms')}ms"
                    f" hb={p.get('heartbeat_interval_ms')}ms"
                )
            lines.append(
                f"  - {p['bdf']} | {p['sku_hint']} ({p['device_id']}) | "
                f"driver={p['driver']} | BAR2={p['lmem_bar_gib']} GiB | "
                f"rebar={p['rebar_enabled']} | {p['link']}{timeout_note}"
            )
    if report.get("pp_partition_examples"):
        ex = ", ".join(
            f"{k}={v}" for k, v in report["pp_partition_examples"].items()
        )
        lines.append(f"Auto PP Partition   : {ex}")
    if report["warnings"]:
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  ! {w}")
    lines.append(f"Recommended Command : {report['recommended_command']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        import sys

        argv = sys.argv[1:]
    report = diagnose_a7x0_environment()
    if "--json" in argv:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_doctor_report(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))
