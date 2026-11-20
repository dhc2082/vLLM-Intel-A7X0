# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU parallelism, PCIe ReBAR / KMD health probing, and oneCCL tuning
for Intel Arc A7X0 (A770 + A750).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Sequence

from .device_detect import A7X0TopologyInfo, A7X0DeviceInfo

# Intel Arc Alchemist (ACM-G10 / DG2) PCI Device IDs
ARC_DG2_PCI_DEVICE_IDS: dict[str, str] = {
    "0x56a0": "Arc A770",
    "0x56a1": "Arc A750",
    "0x56a5": "Arc A580",
    "0x56a6": "Arc A380",
    "0x5690": "Arc A770M",
    "0x5691": "Arc A730M",
}

_REBAR_MIN_APERTURE_BYTES = 1024**3  # 1 GiB (non-ReBAR DG2 exposes 256 MiB BAR2)


@dataclass(frozen=True)
class PCIeDeviceHealth:
    pci_bdf: str
    device_id: str
    sku_hint: str
    kernel_driver: str
    lmem_bar_bytes: int
    rebar_enabled: bool
    link_speed: str = "unknown"
    link_width: str = "unknown"
    preempt_timeout_ms: int | None = None
    heartbeat_interval_ms: int | None = None


@dataclass(frozen=True)
class PCIeReBARReport:
    devices: list[PCIeDeviceHealth] = field(default_factory=list)
    all_rebar_enabled: bool = True
    drivers: tuple[str, ...] = ()
    warnings: list[str] = field(default_factory=list)


def _read_sysfs_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


_IORESOURCE_MEM = 0x00000200
_IORESOURCE_PREFETCH = 0x00002000


def _parse_pci_lmem_bar_bytes(resource_text: str | None) -> int:
    """Parse Linux PCI sysfs `resource` to find discrete GPU VRAM BAR aperture size."""
    if not resource_text:
        return 0
    lines = resource_text.splitlines()
    # Discrete Intel Arc GPUs expose LMEM as a prefetchable memory BAR (usually BAR2).
    candidate_indices = [2, *range(min(6, len(lines)))]
    seen: set[int] = set()
    best_prefetch_size = 0
    best_mem_size = 0
    for idx in candidate_indices:
        if idx in seen or idx >= len(lines):
            continue
        seen.add(idx)
        parts = lines[idx].split()
        if len(parts) < 3:
            continue
        try:
            start = int(parts[0], 16)
            end = int(parts[1], 16)
            flags = int(parts[2], 16)
        except ValueError:
            continue
        if end <= start:
            continue
        size = end - start + 1
        is_mem = bool(flags & _IORESOURCE_MEM)
        is_prefetch = bool(flags & _IORESOURCE_PREFETCH)
        if is_mem and is_prefetch:
            if idx == 2 and size >= 64 * 1024 * 1024:
                return size
            if size > best_prefetch_size:
                best_prefetch_size = size
        elif is_mem and size > best_mem_size:
            best_mem_size = size
    return best_prefetch_size if best_prefetch_size > 0 else best_mem_size


def _read_driver_name(dev_dir: Path) -> str:
    driver_link = dev_dir / "driver"
    try:
        if driver_link.is_symlink():
            return os.path.basename(os.readlink(driver_link))
        if driver_link.exists():
            return driver_link.resolve().name
    except OSError:
        pass
    return "unknown"


def _probe_i915_engine_timeouts(
    dev_dir: Path, sysfs_root: str = "/sys"
) -> tuple[int | None, int | None]:
    """Read Linux i915 compute engine (ccs*/rcs*) preempt & heartbeat timeouts (ms)."""
    card_dirs: list[Path] = []
    drm_dir = dev_dir / "drm"
    if drm_dir.is_dir():
        for entry in sorted(drm_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("card") and entry.name[4:].isdigit():
                card_dirs.append(entry)
                class_card = Path(sysfs_root) / "class" / "drm" / entry.name
                if class_card.is_dir():
                    card_dirs.append(class_card)

    def _collect(prefix: str) -> tuple[list[int], list[int]]:
        preempt_vals: list[int] = []
        hb_vals: list[int] = []
        seen_paths: set[Path] = set()
        for cdir in card_dirs:
            eng_root = cdir / "engine"
            if not eng_root.is_dir():
                continue
            for eng in sorted(eng_root.iterdir(), key=lambda p: p.name):
                if not eng.name.startswith(prefix):
                    continue
                if eng in seen_paths:
                    continue
                seen_paths.add(eng)
                p_txt = _read_sysfs_text(eng / "preempt_timeout_ms")
                if p_txt is not None and p_txt.isdigit():
                    preempt_vals.append(int(p_txt))
                h_txt = _read_sysfs_text(eng / "heartbeat_interval_ms")
                if h_txt is not None and h_txt.isdigit():
                    hb_vals.append(int(h_txt))
        return preempt_vals, hb_vals

    preempt_vals, hb_vals = _collect("ccs")
    if not preempt_vals and not hb_vals:
        preempt_vals, hb_vals = _collect("rcs")

    def _summarize(vals: list[int]) -> int | None:
        if not vals:
            return None
        positives = [v for v in vals if v > 0]
        return min(positives) if positives else 0

    return _summarize(preempt_vals), _summarize(hb_vals)


def _filter_pci_devices_by_affinity_mask(
    devices: list[PCIeDeviceHealth],
) -> list[PCIeDeviceHealth]:
    mask_raw = os.environ.get("ZE_AFFINITY_MASK", "").strip()
    if not mask_raw or mask_raw.lower() in ("all", "-1"):
        return devices
    tokens = [tok.strip() for tok in mask_raw.split(",") if tok.strip()]
    if not tokens:
        return devices

    if any(":" in tok for tok in tokens):
        wanted_lower = {tok.lower() for tok in tokens}
        matched = [d for d in devices if d.pci_bdf.lower() in wanted_lower]
        return matched if matched else devices

    indices: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        root_tok = tok.split(".", 1)[0]
        try:
            idx = int(root_tok)
        except ValueError:
            return devices
        if 0 <= idx < len(devices) and idx not in seen:
            seen.add(idx)
            indices.append(idx)
    if indices:
        return [devices[i] for i in indices]
    return devices


def probe_pcie_rebar_and_driver(sysfs_root: str = "/sys") -> PCIeReBARReport:
    """Inspect Linux PCI sysfs for Arc A7X0 KMD (`xe`/`i915`), ReBAR, and i915 timeouts."""
    pci_root = Path(sysfs_root) / "bus" / "pci" / "devices"
    if not pci_root.is_dir():
        return PCIeReBARReport()

    all_found: list[PCIeDeviceHealth] = []
    for entry in sorted(pci_root.iterdir(), key=lambda p: p.name):
        vendor = (_read_sysfs_text(entry / "vendor") or "").lower()
        dev_id = (_read_sysfs_text(entry / "device") or "").lower()
        if vendor != "0x8086" or dev_id not in ARC_DG2_PCI_DEVICE_IDS:
            continue

        bar_bytes = _parse_pci_lmem_bar_bytes(_read_sysfs_text(entry / "resource"))
        rebar_ok = bar_bytes == 0 or bar_bytes >= _REBAR_MIN_APERTURE_BYTES
        driver = _read_driver_name(entry)
        speed = _read_sysfs_text(entry / "current_link_speed") or "unknown"
        width = _read_sysfs_text(entry / "current_link_width") or "unknown"
        preempt_ms: int | None = None
        hb_ms: int | None = None
        if driver == "i915":
            preempt_ms, hb_ms = _probe_i915_engine_timeouts(
                entry, sysfs_root=sysfs_root
            )
        all_found.append(
            PCIeDeviceHealth(
                pci_bdf=entry.name,
                device_id=dev_id,
                sku_hint=ARC_DG2_PCI_DEVICE_IDS[dev_id],
                kernel_driver=driver,
                lmem_bar_bytes=bar_bytes,
                rebar_enabled=rebar_ok,
                link_speed=speed,
                link_width=width,
                preempt_timeout_ms=preempt_ms,
                heartbeat_interval_ms=hb_ms,
            )
        )

    found = _filter_pci_devices_by_affinity_mask(all_found)

    warnings: list[str] = []
    all_rebar_ok = all(d.rebar_enabled for d in found) if found else True
    drivers = tuple(sorted({d.kernel_driver for d in found if d.kernel_driver != "unknown"}))

    for d in found:
        if not d.rebar_enabled:
            mib = d.lmem_bar_bytes // (1024 * 1024)
            warnings.append(
                f"PCIe {d.pci_bdf} ({d.sku_hint}) Resizable BAR is disabled "
                f"(VRAM BAR aperture = {mib} MiB). Enable 'Above 4G Decoding' and "
                "'Re-Size BAR Support' in BIOS to prevent host-copy bottlenecks "
                "and Level Zero allocation failures."
            )
        if d.link_width.isdigit() and int(d.link_width) <= 4:
            warnings.append(
                f"PCIe {d.pci_bdf} ({d.sku_hint}) is running at x{d.link_width} link width "
                f"({d.link_speed}); multi-GPU AllReduce / PP transfers may be bandwidth-limited."
            )
        if d.kernel_driver == "i915":
            short_preempt = d.preempt_timeout_ms is not None and 0 < d.preempt_timeout_ms < 5000
            short_hb = d.heartbeat_interval_ms is not None and 0 < d.heartbeat_interval_ms < 5000
            if short_preempt or short_hb:
                warnings.append(
                    f"PCIe {d.pci_bdf} ({d.sku_hint}) i915 compute engine has short timeouts "
                    f"(preempt_timeout_ms={d.preempt_timeout_ms}, "
                    f"heartbeat_interval_ms={d.heartbeat_interval_ms}); long-context prefill "
                    "(e.g. 32k Gemma 4) can trigger i915 'Fence expiration time out' stalls. "
                    "Switch to Intel 'xe' KMD or raise/disable ccs* preempt_timeout_ms & "
                    "heartbeat_interval_ms (DG2 Triton query sub-chunking also mitigates this)."
                )

    if "i915" in drivers:
        warnings.append(
            "Intel 'i915' kernel driver active for Arc GPU(s). On Linux kernel >= 6.8+, "
            "switching to Intel 'xe' KMD (or ensuring latest i915 compute firmware) "
            "improves USM/multi-GPU stability."
        )
    if len(drivers) > 1:
        warnings.append(
            f"Mixed kernel drivers detected across Arc GPUs ({', '.join(drivers)}); "
            "bind all Arc GPUs to the same KMD."
        )

    return PCIeReBARReport(
        devices=found,
        all_rebar_enabled=all_rebar_ok,
        drivers=drivers,
        warnings=warnings,
    )


def compute_heterogeneous_pp_partition(
    num_hidden_layers: int,
    topology: A7X0TopologyInfo | Sequence[A7X0DeviceInfo],
    first_stage_overhead: float = 2.0,
    last_stage_overhead: float = 2.0,
    kv_system_headroom_gib: float = 1.5,
) -> str:
    """Compute a VRAM-weighted `VLLM_PP_LAYER_PARTITION` comma string.

    Ensures heterogeneous setups (such as Arc A770 16 GiB + Arc A750 8 GiB)
    shift more transformer layers onto the 16 GiB card while discounting the
    first stage's embedding table and last stage's norm + lm_head memory.

    Returns comma-separated integer layer counts summing strictly to
    `num_hidden_layers`, with at least 1 layer per PP rank.
    """
    devices: list[A7X0DeviceInfo] = (
        list(topology.devices)
        if isinstance(topology, A7X0TopologyInfo)
        else list(topology)
    )
    pp_size = len(devices)
    if pp_size < 2:
        raise ValueError(f"Pipeline partition requires pp_size >= 2, got {pp_size}")
    if num_hidden_layers < pp_size:
        raise ValueError(
            f"num_hidden_layers ({num_hidden_layers}) must be >= pp_size ({pp_size})"
        )

    vram_gib = [max(1.0, d.total_memory_bytes / (1024**3)) for d in devices]
    # Homogeneous VRAM cards get even split; when pp_size > 2 assign remainder
    # to middle stages first so first/last stages keep embedding/lm_head headroom.
    if max(vram_gib) - min(vram_gib) <= 0.5:
        base, rem = divmod(num_hidden_layers, pp_size)
        counts = [base] * pp_size
        if rem > 0:
            if pp_size > 2:
                order = list(range(1, pp_size - 1)) + [0, pp_size - 1]
            else:
                order = list(range(pp_size))
            for idx in order[:rem]:
                counts[idx] += 1
        return ",".join(str(c) for c in counts)

    avail = [max(0.5, g - kv_system_headroom_gib) for g in vram_gib]
    total_avail = sum(avail)
    effective_units = (
        float(num_hidden_layers) + float(first_stage_overhead) + float(last_stage_overhead)
    )

    desired: list[float] = []
    for idx, av in enumerate(avail):
        unit_share = effective_units * (av / total_avail)
        overhead = 0.0
        if idx == 0:
            overhead += float(first_stage_overhead)
        if idx == pp_size - 1:
            overhead += float(last_stage_overhead)
        desired.append(max(0.0, unit_share - overhead - 1.0))

    # Every rank receives at least 1 layer; distribute the remaining via
    # Largest Remainder (Hamilton) apportionment.
    remaining = num_hidden_layers - pp_size
    weight_sum = sum(desired)
    counts = [1] * pp_size
    if remaining > 0:
        if weight_sum <= 0.0:
            weights = avail
            weight_sum = total_avail
        else:
            weights = desired
        exact = [remaining * (w / weight_sum) for w in weights]
        floors = [int(x) for x in exact]
        for i, f in enumerate(floors):
            counts[i] += f
        leftover = remaining - sum(floors)
        if leftover > 0:
            order = sorted(
                range(pp_size),
                key=lambda i: (
                    exact[i] - floors[i],
                    avail[i],
                    1 if (pp_size > 2 and 0 < i < pp_size - 1) else 0,
                ),
                reverse=True,
            )
            for idx in order[:leftover]:
                counts[idx] += 1

    return ",".join(str(c) for c in counts)


def configure_oneccl_for_a7x0(
    world_size: int,
    pci_health: PCIeReBARReport | None = None,
    *,
    apply_env: bool = False,
) -> dict[str, str]:
    """Compute (and optionally apply) safe oneCCL / Level Zero multi-GPU env defaults."""
    if world_size <= 1:
        return {}

    rebar_ok = pci_health.all_rebar_enabled if pci_health is not None else True
    assume_no_p2p = os.environ.get("VLLM_A7X0_ASSUME_NO_P2P", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    env_defaults: dict[str, str] = {
        "ZE_ENABLE_PCI_ID_ORDERING": "1",
        "CCL_ATL_TRANSPORT": "ofi",
        "CCL_ZE_ENABLE": "1",
    }
    # Consumer motherboards or non-ReBAR slots lack clean PCIe P2P / drmfd IPC;
    # socket-based IPC avoids Level Zero hang on consumer Arc setups.
    if assume_no_p2p or not rebar_ok:
        env_defaults["CCL_ZE_IPC_EXCHANGE"] = "sockets"

    if apply_env:
        for k, v in env_defaults.items():
            os.environ.setdefault(k, v)

    return env_defaults


def resolve_model_num_hidden_layers(model_config: Any) -> int | None:
    """Best-effort extraction of total `num_hidden_layers` from vLLM ModelConfig."""
    if model_config is None:
        return None
    total_fn = getattr(model_config, "get_total_num_hidden_layers", None)
    if callable(total_fn):
        try:
            val = total_fn()
            if isinstance(val, int) and val > 0:
                return val
        except Exception:
            pass
    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(model_config, "hf_text_config", None)
    for cfg in (text_cfg, hf_cfg, model_config):
        if cfg is None:
            continue
        for attr in ("num_hidden_layers", "n_layer", "num_layers"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return None
