# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 5: heterogeneous multi-GPU PP, PCIe/ReBAR probe & XPU Graph guard."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))
sys.path.insert(0, str(ROOT_DIR / "tests"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


def _write_fake_pci_device(
    pci_root: Path,
    bdf: str,
    *,
    vendor: str,
    device: str,
    bar2_size_bytes: int,
    driver_name: str,
    link_speed: str = "16.0 GT/s PCIe",
    link_width: str = "8",
) -> None:
    dev_dir = pci_root / bdf
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "vendor").write_text(vendor + "\n", encoding="utf-8")
    (dev_dir / "device").write_text(device + "\n", encoding="utf-8")
    (dev_dir / "current_link_speed").write_text(link_speed + "\n", encoding="utf-8")
    (dev_dir / "current_link_width").write_text(link_width + "\n", encoding="utf-8")

    # Linux sysfs PCI resource format (BAR0 = 16 MiB MMIO, BAR2 = LMEM aperture)
    bar0_start = 0x100000000
    bar0_end = bar0_start + (16 * 1024 * 1024) - 1
    bar2_start = 0x4000000000
    bar2_end = bar2_start + bar2_size_bytes - 1
    zero_line = "0x0000000000000000 0x0000000000000000 0x0000000000000000"
    lines = [
        f"0x{bar0_start:016x} 0x{bar0_end:016x} 0x0000000000040200",
        zero_line,
        f"0x{bar2_start:016x} 0x{bar2_end:016x} 0x000000000014220c",
        zero_line,
        zero_line,
        zero_line,
    ]
    (dev_dir / "resource").write_text("\n".join(lines) + "\n", encoding="utf-8")

    drv_target = pci_root.parent / "drivers" / driver_name
    drv_target.mkdir(parents=True, exist_ok=True)
    (dev_dir / "driver").symlink_to(drv_target)


class TestA7X0MultiGPUAndGuards(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_heterogeneous_pp_partition_balances_a770_and_a750(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps(
                    name="Intel(R) Arc(TM) A770 Graphics",
                    total_memory=16 * (1024**3),
                    max_compute_units=512,
                ),
                FakeXPUProps(
                    name="Intel(R) Arc(TM) A750 Graphics",
                    total_memory=8 * (1024**3),
                    max_compute_units=448,
                ),
            ]
        )
        from vllm_intel_a7x0.device_detect import get_a7x0_topology_info
        from vllm_intel_a7x0.multi_gpu import compute_heterogeneous_pp_partition

        topo = get_a7x0_topology_info()
        for total_layers in (28, 32, 36, 64):
            part = compute_heterogeneous_pp_partition(total_layers, topo)
            counts = [int(x) for x in part.split(",")]
            self.assertEqual(len(counts), 2)
            self.assertEqual(sum(counts), total_layers)
            self.assertTrue(all(c >= 1 for c in counts))
            # 16 GiB A770 receives strictly more layers than 8 GiB A750
            self.assertGreater(counts[0], counts[1])

        # Reverse order [A750 8G, A770 16G] puts more layers on rank 1
        rev_part = compute_heterogeneous_pp_partition(32, list(reversed(topo.devices)))
        rev_counts = [int(x) for x in rev_part.split(",")]
        self.assertEqual(sum(rev_counts), 32)
        self.assertGreater(rev_counts[1], rev_counts[0])

        # Homogeneous 16G + 16G yields even split
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
            ]
        )
        even_topo = get_a7x0_topology_info()
        self.assertEqual(compute_heterogeneous_pp_partition(32, even_topo), "16,16")

        with self.assertRaises(ValueError):
            compute_heterogeneous_pp_partition(1, even_topo)

    def test_pcie_rebar_and_driver_sysfs_probe(self) -> None:
        from vllm_intel_a7x0.multi_gpu import (
            configure_oneccl_for_a7x0,
            probe_pcie_rebar_and_driver,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pci_root = Path(tmpdir) / "bus" / "pci" / "devices"
            _write_fake_pci_device(
                pci_root,
                "0000:03:00.0",
                vendor="0x8086",
                device="0x56a0",
                bar2_size_bytes=16 * (1024**3),
                driver_name="xe",
                link_width="16",
            )
            _write_fake_pci_device(
                pci_root,
                "0000:04:00.0",
                vendor="0x8086",
                device="0x56a1",
                bar2_size_bytes=8 * (1024**3),
                driver_name="xe",
                link_width="8",
            )
            healthy = probe_pcie_rebar_and_driver(sysfs_root=tmpdir)
            self.assertEqual(len(healthy.devices), 2)
            self.assertTrue(healthy.all_rebar_enabled)
            self.assertEqual(healthy.drivers, ("xe",))
            self.assertEqual(healthy.warnings, [])

        with tempfile.TemporaryDirectory() as tmpdir2:
            pci_root2 = Path(tmpdir2) / "bus" / "pci" / "devices"
            _write_fake_pci_device(
                pci_root2,
                "0000:03:00.0",
                vendor="0x8086",
                device="0x56a0",
                bar2_size_bytes=256 * (1024**2),
                driver_name="i915",
                link_width="4",
            )
            degraded = probe_pcie_rebar_and_driver(sysfs_root=tmpdir2)
            self.assertFalse(degraded.all_rebar_enabled)
            self.assertEqual(degraded.drivers, ("i915",))
            joined = "\n".join(degraded.warnings)
            self.assertIn("Resizable BAR", joined)
            self.assertIn("i915", joined)
            self.assertIn("x4", joined)

            env_cfg = configure_oneccl_for_a7x0(2, pci_health=degraded, apply_env=False)
            self.assertEqual(env_cfg["ZE_ENABLE_PCI_ID_ORDERING"], "1")
            self.assertEqual(env_cfg["CCL_ZE_IPC_EXCHANGE"], "sockets")

    def test_xpu_graph_guard_and_auto_pp_in_check_and_update_config(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
            ]
        )
        import torch
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        # Default: static XPU graphs disabled on DG2
        os.environ.pop("VLLM_A7X0_ENABLE_XPU_GRAPH", None)
        os.environ.pop("VLLM_PP_LAYER_PARTITION", None)
        self.assertFalse(ArcA7X0Platform.support_static_graph_mode())

        cfg = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                dtype=torch.float16,
                use_fp64_gumbel=False,
                hf_config=types.SimpleNamespace(num_hidden_layers=32),
            ),
            parallel_config=types.SimpleNamespace(
                world_size=2,
                tensor_parallel_size=1,
                pipeline_parallel_size=2,
            ),
            compilation_config=types.SimpleNamespace(cudagraph_mode=3),
            additional_config={},
        )
        ArcA7X0Platform.check_and_update_config(cfg)

        self.assertEqual(cfg.compilation_config.cudagraph_mode, 0)
        self.assertIn("VLLM_PP_LAYER_PARTITION", os.environ)
        parts = [int(x) for x in os.environ["VLLM_PP_LAYER_PARTITION"].split(",")]
        self.assertEqual(sum(parts), 32)
        self.assertGreater(parts[0], parts[1])

        # Explicit opt-in enables static XPU graph mode
        os.environ["VLLM_A7X0_ENABLE_XPU_GRAPH"] = "1"
        self.assertTrue(ArcA7X0Platform.support_static_graph_mode())

    def test_doctor_integrates_sysfs_rebar_and_pp_examples(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * (1024**3), 512),
                FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * (1024**3), 448),
            ]
        )
        from vllm_intel_a7x0.doctor import diagnose_a7x0_environment, format_doctor_report

        with tempfile.TemporaryDirectory() as tmpdir:
            pci_root = Path(tmpdir) / "bus" / "pci" / "devices"
            _write_fake_pci_device(
                pci_root,
                "0000:03:00.0",
                vendor="0x8086",
                device="0x56a0",
                bar2_size_bytes=16 * (1024**3),
                driver_name="xe",
            )
            _write_fake_pci_device(
                pci_root,
                "0000:04:00.0",
                vendor="0x8086",
                device="0x56a1",
                bar2_size_bytes=8 * (1024**3),
                driver_name="xe",
            )
            rep = diagnose_a7x0_environment(sysfs_root=tmpdir)
            self.assertTrue(rep["all_rebar_enabled"])
            self.assertEqual(rep["pcie_drivers"], ["xe"])
            self.assertIn("32_layers", rep["pp_partition_examples"])
            txt = format_doctor_report(rep)
            self.assertIn("PCIe / KMD Devices:", txt)
            self.assertIn("Auto PP Partition", txt)


if __name__ == "__main__":
    unittest.main()
