"""Hardware detection and SKU topology helpers for Intel Arc A7X0 (DG2 / ACM-G10)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

try:
    import torch
except ImportError:  # pragma: no cover - allow torchless preflight CLI usage
    torch = None  # type: ignore[assignment]

# Intel Arc Alchemist DG2 / ACM-G10 naming & identifier patterns
A770_PATTERNS = ("a770",)
A750_PATTERNS = ("a750",)
A7X0_GENERIC_PATTERNS = ("a7xx", "arc(tm) a7", "arc a7", "dg2", "acm-g10")
A770_XE_CORES = 32
A750_XE_CORES = 28  # A750 is ~1/8th cut down vs A770 (28 vs 32 Xe-cores)
XVES_PER_XE_CORE = 16  # 512 XVEs on A770, 448 XVEs on A750

SkuType = Literal["A770-16G", "A770-8G", "A750-8G", "A7X0-DG2", "NON_A7X0"]


@dataclass(frozen=True)
class A7X0DeviceInfo:
    device_id: int
    name: str
    sku: SkuType
    xe_cores: int
    max_compute_units: int
    total_memory_bytes: int

    @property
    def total_memory_gib(self) -> float:
        return self.total_memory_bytes / (1024**3)


@dataclass(frozen=True)
class A7X0TopologyInfo:
    devices: tuple[A7X0DeviceInfo, ...]
    is_homogeneous: bool
    min_memory_bytes: int
    total_memory_bytes: int
    recommended_parallelism: str
    warnings: tuple[str, ...]


def _safe_xpu_available() -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def _safe_device_count() -> int:
    if not _safe_xpu_available():
        return 0
    return int(torch.xpu.device_count())


def is_arc_a7x0_name(device_name: str) -> bool:
    lower = device_name.lower()
    return any(
        pat in lower
        for pat in (*A770_PATTERNS, *A750_PATTERNS, *A7X0_GENERIC_PATTERNS)
    )


def is_arc_a7x0_device(device_id: int = 0) -> bool:
    if not _safe_xpu_available():
        return False
    count = _safe_device_count()
    if not (0 <= device_id < count):
        return False
    return is_arc_a7x0_name(torch.xpu.get_device_name(device_id))


def has_any_arc_a7x0() -> bool:
    count = _safe_device_count()
    return any(is_arc_a7x0_device(i) for i in range(count))


def classify_a7x0_device(device_id: int = 0) -> A7X0DeviceInfo:
    name = torch.xpu.get_device_name(device_id)
    props = torch.xpu.get_device_properties(device_id)
    total_mem = int(getattr(props, "total_memory", 0))
    compute_units = int(getattr(props, "max_compute_units", 0))
    lower = name.lower()

    if not is_arc_a7x0_name(name):
        return A7X0DeviceInfo(
            device_id=device_id,
            name=name,
            sku="NON_A7X0",
            xe_cores=max(0, compute_units // XVES_PER_XE_CORE),
            max_compute_units=compute_units,
            total_memory_bytes=total_mem,
        )

    is_16g = total_mem >= 12 * (1024**3)
    if any(p in lower for p in A770_PATTERNS):
        sku: SkuType = "A770-16G" if is_16g else "A770-8G"
        xe_cores = (
            compute_units // XVES_PER_XE_CORE
            if compute_units > 0
            else A770_XE_CORES
        )
    elif any(p in lower for p in A750_PATTERNS):
        sku = "A750-8G"
        xe_cores = (
            compute_units // XVES_PER_XE_CORE
            if compute_units > 0
            else A750_XE_CORES
        )
    else:
        # Infer from XVE count if PCI device string reports generic DG2 / ACM-G10
        if compute_units in (448, A750_XE_CORES):
            xe_cores = A750_XE_CORES
            sku = "A750-8G"
        elif compute_units in (512, A770_XE_CORES):
            xe_cores = A770_XE_CORES
            sku = "A770-16G" if is_16g else "A770-8G"
        else:
            xe_cores = (
                compute_units // XVES_PER_XE_CORE
                if compute_units > 0
                else A770_XE_CORES
            )
            sku = "A7X0-DG2"

    effective_cu = compute_units if compute_units > 0 else xe_cores * XVES_PER_XE_CORE
    return A7X0DeviceInfo(
        device_id=device_id,
        name=name,
        sku=sku,
        xe_cores=xe_cores,
        max_compute_units=effective_cu,
        total_memory_bytes=total_mem,
    )


def get_a7x0_topology_info(device_ids: list[int] | None = None) -> A7X0TopologyInfo:
    if device_ids is None:
        device_ids = list(range(_safe_device_count()))
    infos = tuple(classify_a7x0_device(i) for i in device_ids)
    if not infos:
        return A7X0TopologyInfo(
            devices=(),
            is_homogeneous=True,
            min_memory_bytes=0,
            total_memory_bytes=0,
            recommended_parallelism="single",
            warnings=("No XPU devices detected.",),
        )

    skus = {d.sku for d in infos}
    xe_set = {d.xe_cores for d in infos}
    mems = [d.total_memory_bytes for d in infos if d.total_memory_bytes > 0]
    min_mem = min(mems) if mems else 0
    total_mem = sum(mems)
    is_homogeneous = len(skus) == 1 and len(xe_set) == 1

    warnings: list[str] = []
    if len(infos) == 1:
        recommended = "single"
    elif is_homogeneous:
        recommended = "tp_or_pp"
    else:
        recommended = "pp_recommended"
        warnings.append(
            "Heterogeneous Arc A7X0 topology detected "
            f"({[(d.device_id, d.sku, d.xe_cores, round(d.total_memory_gib, 1)) for d in infos]}). "
            "Tensor parallelism (TP) is bounded by the smallest GDDR6 card "
            f"({min_mem / (1024**3):.1f} GiB) and slowest Xe-core tier "
            f"({min(xe_set)} Xe-cores); consider Pipeline Parallelism (PP) or "
            "capping KV cache utilization to avoid OOM on 8 GiB A750/A770-8G cards."
        )

    return A7X0TopologyInfo(
        devices=infos,
        is_homogeneous=is_homogeneous,
        min_memory_bytes=min_mem,
        total_memory_bytes=total_mem,
        recommended_parallelism=recommended,
        warnings=tuple(warnings),
    )
