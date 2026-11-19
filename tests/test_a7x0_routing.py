import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from _mock_env import install_mock_torch_and_vllm  # noqa: E402


class TestA7X0OpsRouting(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = dict(os.environ)
        install_mock_torch_and_vllm()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_w4a16_backend_selection(self) -> None:
        import torch
        from vllm_intel_a7x0.ops_routing import select_w4a16_kernel_backend

        # Without _a7x0_C loaded -> falls back cleanly to oneDNN W4A16
        self.assertEqual(
            select_w4a16_kernel_backend(1, 4096, 4096, has_zero_points=False),
            "onednn_w4a16",
        )

        # Simulate compiled _a7x0_C extension present
        torch.ops._a7x0_C = SimpleNamespace(esimd_gemv_w4a16=lambda *a, **k: None)
        self.assertEqual(
            select_w4a16_kernel_backend(1, 4096, 4096, has_zero_points=False),
            "a7x0_esimd_w4a16",
        )
        # Both symmetric and asymmetric W4A16 decode (1 <= M <= 4, group_size=128) use ESIMD
        self.assertEqual(
            select_w4a16_kernel_backend(1, 4096, 4096, has_zero_points=True),
            "a7x0_esimd_w4a16",
        )
        # Prefill batch M > 4 or non-128 group_size falls back to oneDNN
        self.assertEqual(
            select_w4a16_kernel_backend(32, 4096, 4096, has_zero_points=False),
            "onednn_w4a16",
        )
        self.assertEqual(
            select_w4a16_kernel_backend(
                1, 4096, 4096, group_size=64, has_zero_points=True
            ),
            "onednn_w4a16",
        )

    def test_gdn_oot_override_forces_triton(self) -> None:
        from vllm.model_executor.custom_op import op_registry_oot
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        from vllm_intel_a7x0.ops_routing import register_gdn_triton_override

        self.assertTrue(register_gdn_triton_override())
        self.assertIn("QwenGatedDeltaNetAttention", op_registry_oot)

        layer = QwenGatedDeltaNetAttention(backend="sycl")
        self.assertEqual(layer.gdn_xpu_backend, "triton")
        self.assertEqual(layer.forward_xpu(), ("xpu", "triton"))

        os.environ["VLLM_A7X0_GDN_MODE"] = "cuda"
        layer_cuda = QwenGatedDeltaNetAttention(backend="sycl")
        self.assertEqual(layer_cuda._forward_method(), ("cuda_fla_triton",))


if __name__ == "__main__":
    unittest.main()
