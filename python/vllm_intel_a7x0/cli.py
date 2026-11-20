# SPDX-License-Identifier: Apache-2.0
"""Unified `vllm-a7x0` CLI: capacity planner, diagnostics & launch wrapper."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
import subprocess
import sys
from typing import Any

from .device_detect import A7X0DeviceInfo, A7X0TopologyInfo, get_a7x0_topology_info
from .doctor import build_recommended_serve_args, main as doctor_main
from .multi_gpu import (
    compute_heterogeneous_pp_partition,
    configure_oneccl_for_a7x0,
    probe_pcie_rebar_and_driver,
)

# Predefined SKU topology presets for offline preflight planning / dry-runs
SKU_PRESETS: dict[str, list[A7X0DeviceInfo]] = {
    "A770-16G": [
        A7X0DeviceInfo(0, "Intel(R) Arc(TM) A770 Graphics", "A770-16G", 32, 512, 16 * (1024**3))
    ],
    "A770-8G": [
        A7X0DeviceInfo(0, "Intel(R) Arc(TM) A770 Graphics", "A770-8G", 32, 512, 8 * (1024**3))
    ],
    "A750-8G": [
        A7X0DeviceInfo(0, "Intel(R) Arc(TM) A750 Graphics", "A750-8G", 28, 448, 8 * (1024**3))
    ],
    "2xA770-16G": [
        A7X0DeviceInfo(0, "Intel(R) Arc(TM) A770 Graphics", "A770-16G", 32, 512, 16 * (1024**3)),
        A7X0DeviceInfo(1, "Intel(R) Arc(TM) A770 Graphics", "A770-16G", 32, 512, 16 * (1024**3)),
    ],
    "2xA750-8G": [
        A7X0DeviceInfo(0, "Intel(R) Arc(TM) A750 Graphics", "A750-8G", 28, 448, 8 * (1024**3)),
        A7X0DeviceInfo(1, "Intel(R) Arc(TM) A750 Graphics", "A750-8G", 28, 448, 8 * (1024**3)),
    ],
    "A770-16G+A750-8G": [
        A7X0DeviceInfo(0, "Intel(R) Arc(TM) A770 Graphics", "A770-16G", 32, 512, 16 * (1024**3)),
        A7X0DeviceInfo(1, "Intel(R) Arc(TM) A750 Graphics", "A750-8G", 28, 448, 8 * (1024**3)),
    ],
}

_QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "fp16": 2.0,
    "float16": 2.0,
    "w8a16": 1.05,
    "int8": 1.05,
    "w4a16": 0.58,
    "awq": 0.58,
    "gptq": 0.58,
    "int4": 0.58,
}


@dataclass(frozen=True)
class CapacityPlan:
    sku_summary: str
    device_count: int
    total_vram_gib: float
    parallelism_mode: str
    pp_partition: str | None
    weights_gib: float
    kv_bytes_per_token: int
    kv_headroom_gib: float
    max_kv_tokens: int
    max_concurrent_seqs_at_ctx: int
    context_len: int
    fits: bool
    recommended_gpu_memory_utilization: float
    notes: list[str]


def _topology_from_preset(sku_preset: str) -> A7X0TopologyInfo:
    if sku_preset not in SKU_PRESETS:
        raise ValueError(
            f"Unknown preset '{sku_preset}'. Choices: {', '.join(SKU_PRESETS)}"
        )
    devs = tuple(SKU_PRESETS[sku_preset])
    vrams = [d.total_memory_bytes for d in devs]
    skus = {d.sku for d in devs}
    xe_set = {d.xe_cores for d in devs}
    is_homog = len(devs) <= 1 or (len(skus) == 1 and len(xe_set) == 1)
    if len(devs) <= 1:
        par = "single"
    elif is_homog:
        par = "tp"
    else:
        par = "pp"
    return A7X0TopologyInfo(
        devices=devs,
        is_homogeneous=is_homog,
        min_memory_bytes=min(vrams),
        total_memory_bytes=sum(vrams),
        recommended_parallelism=par,
        warnings=(),
    )


def resolve_topology(sku_preset: str | None = None) -> A7X0TopologyInfo:
    if sku_preset:
        return _topology_from_preset(sku_preset)
    topo = get_a7x0_topology_info()
    if topo.devices:
        return topo
    return _topology_from_preset("A770-16G")


def plan_model_deployment(
    *,
    params_b: float,
    quant: str = "w4a16",
    layers: int = 32,
    kv_heads: int = 8,
    head_dim: int = 128,
    context_len: int = 8192,
    sku_preset: str | None = None,
) -> CapacityPlan:
    """Estimate weights, KV budget, max concurrency & PP partition on Arc A7X0."""
    topo = resolve_topology(sku_preset)
    q_key = quant.strip().lower()
    if q_key not in _QUANT_BYTES_PER_PARAM:
        raise ValueError(
            f"Unsupported quant '{quant}'. Supported: {', '.join(sorted(_QUANT_BYTES_PER_PARAM))}"
        )

    weights_bytes = params_b * 1e9 * _QUANT_BYTES_PER_PARAM[q_key]
    weights_gib = weights_bytes / (1024**3)
    # 2 (K + V) * layers * kv_heads * head_dim * 2B (FP16 KV cache on DG2)
    kv_bytes_per_token = 2 * int(layers) * int(kv_heads) * int(head_dim) * 2

    n_devs = len(topo.devices)
    total_vram_gib = topo.total_memory_bytes / (1024**3)
    min_vram_gib = topo.min_memory_bytes / (1024**3)
    gpu_util = 0.90 if min_vram_gib <= 9.0 else 0.92
    # Reserve ~1.1 GiB per card for SYCL/LevelZero runtime, activations, Triton workspace
    runtime_overhead_gib = 1.1
    notes: list[str] = []
    pp_partition: str | None = None

    if n_devs <= 1:
        par_mode = "single"
        usable_gib = min_vram_gib * gpu_util - runtime_overhead_gib
        kv_headroom_gib = max(0.0, usable_gib - weights_gib)
    elif topo.is_homogeneous:
        par_mode = f"TP={n_devs}"
        # Tensor Parallel shards weights across all homogeneous cards; bottlenecked per rank
        per_rank_usable = min_vram_gib * gpu_util - runtime_overhead_gib
        per_rank_weights = weights_gib / n_devs
        kv_headroom_gib = max(0.0, (per_rank_usable - per_rank_weights) * n_devs)
        notes.append("Homogeneous dual/multi-card topology supports Tensor Parallelism.")
    else:
        par_mode = f"PP={n_devs}"
        pp_partition = compute_heterogeneous_pp_partition(layers, topo)
        counts = [int(x) for x in pp_partition.split(",")]
        # Bottlenecked by tightest stage ratio against its layer proportion
        kv_shares: list[float] = []
        for idx, dev in enumerate(topo.devices):
            dev_usable = dev.total_memory_gib * gpu_util - runtime_overhead_gib
            dev_weight = weights_gib * (counts[idx] / float(layers))
            # Stage holds KV cache proportional to its assigned layers
            dev_kv_free = max(0.0, dev_usable - dev_weight)
            kv_shares.append(dev_kv_free * (layers / float(counts[idx])))
        kv_headroom_gib = max(0.0, min(kv_shares))
        notes.append(
            f"Mixed A770+A750 topology: auto VLLM_PP_LAYER_PARTITION={pp_partition} avoids 8GB OOM."
        )

    fits = kv_headroom_gib >= 0.25
    max_kv_tokens = int((kv_headroom_gib * (1024**3)) // max(1, kv_bytes_per_token))
    max_seqs = max_kv_tokens // max(1, context_len)
    if not fits:
        notes.append(
            "Model weights + runtime overhead exceed available VRAM. Use W4A16 quantization, "
            "fewer layers/smaller model, or multi-card TP/PP."
        )
    elif max_seqs == 0:
        notes.append(
            f"Weights fit, but KV headroom ({kv_headroom_gib:.2f} GiB) cannot hold a full "
            f"{context_len}-token sequence; lower --max-model-len to {max_kv_tokens}."
        )

    sku_summary = " + ".join(d.sku for d in topo.devices)
    return CapacityPlan(
        sku_summary=sku_summary,
        device_count=n_devs,
        total_vram_gib=round(total_vram_gib, 2),
        parallelism_mode=par_mode,
        pp_partition=pp_partition,
        weights_gib=round(weights_gib, 2),
        kv_bytes_per_token=kv_bytes_per_token,
        kv_headroom_gib=round(kv_headroom_gib, 2),
        max_kv_tokens=max_kv_tokens,
        max_concurrent_seqs_at_ctx=max_seqs,
        context_len=context_len,
        fits=fits,
        recommended_gpu_memory_utilization=gpu_util,
        notes=notes,
    )


def build_launch_spec(
    *,
    model: str,
    sku_preset: str | None = None,
    layers: int | None = None,
    extra_args: list[str] | None = None,
    use_custom_attn: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Build DG2-safe environment variables and `vllm serve` CLI command."""
    topo = resolve_topology(sku_preset)
    pci_health = probe_pcie_rebar_and_driver() if sku_preset is None else None
    n_devs = len(topo.devices)

    env_updates: dict[str, str] = {
        "VLLM_TRITON_USE_TD": os.environ.get("VLLM_TRITON_USE_TD", "0"),
        "VLLM_XPU_USE_SAMPLER_KERNEL": os.environ.get("VLLM_XPU_USE_SAMPLER_KERNEL", "0"),
        "VLLM_XPU_FORCE_N_CONTIG_WEIGHT": os.environ.get(
            "VLLM_XPU_FORCE_N_CONTIG_WEIGHT", "0"
        ),
        "VLLM_A7X0_ENABLE_XPU_GRAPH": os.environ.get("VLLM_A7X0_ENABLE_XPU_GRAPH", "0"),
    }
    if use_custom_attn:
        env_updates["VLLM_A7X0_USE_CUSTOM_ATTN"] = "1"

    if n_devs > 1:
        env_updates.update(configure_oneccl_for_a7x0(n_devs, pci_health=pci_health))
        if not topo.is_homogeneous and "VLLM_PP_LAYER_PARTITION" not in os.environ:
            layer_count = layers if layers is not None else 32
            env_updates["VLLM_PP_LAYER_PARTITION"] = compute_heterogeneous_pp_partition(
                layer_count, topo
            )

    cmd = build_recommended_serve_args(topo, model=model)
    if extra_args:
        cmd.extend(extra_args)
    return env_updates, cmd


def _format_plan(plan: CapacityPlan) -> str:
    lines = [
        "=== vLLM-Intel-A7X0 Capacity & Parallelism Plan ===",
        f"Topology           : {plan.sku_summary} ({plan.device_count} GPU(s), {plan.total_vram_gib} GiB total)",
        f"Parallelism Mode   : {plan.parallelism_mode}"
        + (f" (VLLM_PP_LAYER_PARTITION={plan.pp_partition})" if plan.pp_partition else ""),
        f"Estimated Weights  : {plan.weights_gib} GiB",
        f"KV Bytes / Token   : {plan.kv_bytes_per_token:,} B (FP16)",
        f"KV Cache Headroom  : {plan.kv_headroom_gib} GiB",
        f"Max KV Capacity    : {plan.max_kv_tokens:,} tokens ({plan.max_concurrent_seqs_at_ctx} seqs @ ctx={plan.context_len})",
        f"Recommended Util   : --gpu-memory-utilization {plan.recommended_gpu_memory_utilization}",
        f"Deployment Viable  : {plan.fits}",
    ]
    for n in plan.notes:
        lines.append(f"Note               : {n}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vllm-a7x0",
        description="Intel Arc A770 / A750 Accelerator CLI for vLLM",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    doc_p = sub.add_parser("doctor", help="Run hardware, ReBAR & plugin diagnostics.")
    doc_p.add_argument("--json", action="store_true")

    plan_p = sub.add_parser("plan", help="Estimate VRAM, KV tokens & PP split.")
    plan_p.add_argument("--params-b", type=float, required=True, help="Billions of parameters (e.g. 7, 14, 32).")
    plan_p.add_argument("--quant", default="w4a16", help="fp16, w8a16, w4a16/awq/gptq.")
    plan_p.add_argument("--layers", type=int, default=32)
    plan_p.add_argument("--kv-heads", type=int, default=8)
    plan_p.add_argument("--head-dim", type=int, default=128)
    plan_p.add_argument("--context-len", type=int, default=8192)
    plan_p.add_argument("--sku", choices=list(SKU_PRESETS.keys()), default=None)
    plan_p.add_argument("--json", action="store_true")

    serve_p = sub.add_parser("serve", help="Launch `vllm serve` with safe DG2 defaults.")
    serve_p.add_argument("model", help="HuggingFace model ID or local path.")
    serve_p.add_argument("--sku", choices=list(SKU_PRESETS.keys()), default=None)
    serve_p.add_argument("--layers", type=int, default=None, help="Hidden layers (for mixed PP auto-split).")
    serve_p.add_argument("--use-custom-attn", action="store_true")
    serve_p.add_argument("--dry-run", action="store_true", help="Print env + command without starting server.")
    serve_p.add_argument("--json", action="store_true")

    args, unknown = parser.parse_known_args(argv)

    if args.subcommand == "doctor":
        doc_args = ["--json"] if args.json else []
        return doctor_main(doc_args)

    if args.subcommand == "plan":
        plan = plan_model_deployment(
            params_b=args.params_b,
            quant=args.quant,
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            context_len=args.context_len,
            sku_preset=args.sku,
        )
        if args.json:
            print(json.dumps(asdict(plan), indent=2))
        else:
            print(_format_plan(plan))
        return 0

    if args.subcommand == "serve":
        env_updates, cmd = build_launch_spec(
            model=args.model,
            sku_preset=args.sku,
            layers=args.layers,
            extra_args=unknown,
            use_custom_attn=args.use_custom_attn,
        )
        if args.dry_run:
            if args.json:
                print(json.dumps({"env": env_updates, "command": cmd}, indent=2))
            else:
                env_str = " ".join(f"{k}={v}" for k, v in env_updates.items())
                print(f"{env_str} {' '.join(cmd)}")
            return 0
        merged_env = os.environ.copy()
        merged_env.update(env_updates)
        proc = subprocess.run(cmd, env=merged_env, check=False)
        return int(proc.returncode)

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
