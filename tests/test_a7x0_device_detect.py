import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


class TestDeviceDetect(unittest.TestCase):
    def setUp(self) -> None:
        self.state = install_mock_torch_and_vllm()
        from vllm_intel_a7x0 import device_detect

        self.dd = device_detect

    def test_a770_16g_classification(self) -> None:
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3, 512)
        ]
        info = self.dd.classify_a7x0_device(0)
        self.assertEqual(info.sku, "A770-16G")
        self.assertEqual(info.xe_cores, 32)
        self.assertEqual(info.max_compute_units, 512)
        self.assertTrue(self.dd.is_arc_a7x0_device(0))

    def test_a750_cut_die_classification(self) -> None:
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * 1024**3, 448)
        ]
        info = self.dd.classify_a7x0_device(0)
        self.assertEqual(info.sku, "A750-8G")
        self.assertEqual(info.xe_cores, 28)
        self.assertEqual(info.max_compute_units, 448)
        self.assertTrue(self.dd.is_arc_a7x0_device(0))

    def test_generic_dg2_infers_xe_cores(self) -> None:
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) DG2 Engineering", 8 * 1024**3, 448)
        ]
        info = self.dd.classify_a7x0_device(0)
        self.assertEqual(info.sku, "A750-8G")
        self.assertEqual(info.xe_cores, 28)

    def test_non_a7x0_excluded(self) -> None:
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) B580 Graphics", 12 * 1024**3, 160)
        ]
        self.assertFalse(self.dd.is_arc_a7x0_device(0))
        self.assertFalse(self.dd.has_any_arc_a7x0())
        info = self.dd.classify_a7x0_device(0)
        self.assertEqual(info.sku, "NON_A7X0")

    def test_heterogeneous_a770_plus_a750_topology_warns(self) -> None:
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3, 512),
            FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * 1024**3, 448),
        ]
        topo = self.dd.get_a7x0_topology_info()
        self.assertFalse(topo.is_homogeneous)
        self.assertEqual(topo.min_memory_bytes, 8 * 1024**3)
        self.assertEqual(topo.recommended_parallelism, "pp_recommended")
        self.assertEqual(len(topo.warnings), 1)
        self.assertIn("8.0 GiB", topo.warnings[0])

    def test_homogeneous_dual_a770_topology(self) -> None:
        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3, 512),
            FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3, 512),
        ]
        topo = self.dd.get_a7x0_topology_info()
        self.assertTrue(topo.is_homogeneous)
        self.assertEqual(topo.recommended_parallelism, "tp_or_pp")
        self.assertEqual(topo.warnings, ())


if __name__ == "__main__":
    unittest.main()
