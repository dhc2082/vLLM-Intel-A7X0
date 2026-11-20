"""vLLM entry-point plugins for Intel Arc A770 / A750 (DG2 / Xe-HPG)."""

from __future__ import annotations

import os

from .device_detect import has_any_arc_a7x0


def a7x0_platform_plugin() -> str | None:
    """Activate ArcA7X0Platform when an Intel Arc A770/A750 (DG2) GPU is present.

    Can also be forced in heterogeneous environments via VLLM_A7X0_FORCE_ENABLE=1.
    """
    os.environ.setdefault("ZE_ENABLE_PCI_ID_ORDERING", "1")
    force = os.environ.get("VLLM_A7X0_FORCE_ENABLE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if force or has_any_arc_a7x0():
        return "vllm_intel_a7x0.platform.ArcA7X0Platform"
    return None


def register_a7x0_ops() -> None:
    """General vLLM plugin entry point for Arc A7X0 custom op/layer overrides."""
    os.environ.setdefault("ZE_ENABLE_PCI_ID_ORDERING", "1")
    force = os.environ.get("VLLM_A7X0_FORCE_ENABLE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if force or has_any_arc_a7x0():
        from .ops_routing import register_all_a7x0_ops

        register_all_a7x0_ops()
