# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 7: DG2 FusedMoE tuning, ESIMD SwiGLU & RoPE dispatch, and setup gating."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))
sys.path.insert(0, str(ROOT_DIR / "tests"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


class TestA7X0MoeActRopeAndBuildGating(unittest.TestCase):
    def setUp(self) -> None:
        install_mock_torch_and_vllm(
            [
                FakeXPUProps(
                    name="Intel(R) Arc(TM) A770 Graphics",
                    total_memory=16 * (1024**3),
                    max_compute_units=512,
                )
            ]
        )
        self._env_backup = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_dg2_fused_moe_configs_keep_num_stages_1_and_safe_tiles(self) -> None:
        from vllm_intel_a7x0.moe_a7x0_config import get_dg2_fused_moe_config

        # Small-batch FP16 decode
        dec_cfg = get_dg2_fused_moe_config(
            m=2, num_experts=64, n=1408, k=2048, topk=8, dtype="float16"
        )
        self.assertEqual(dec_cfg["num_stages"], 1)
        self.assertEqual(dec_cfg["num_warps"], 4)
        self.assertEqual(dec_cfg["BLOCK_SIZE_M"], 16)
        self.assertEqual(dec_cfg["BLOCK_SIZE_N"], 64)
        self.assertEqual(dec_cfg["BLOCK_SIZE_K"], 32)

        # Prefill MoE clamps BLOCK_SIZE_M <= 64 and num_stages=1 (no OutOfResources)
        pre_cfg = get_dg2_fused_moe_config(
            m=512, num_experts=128, n=1408, k=2048, topk=8, dtype="float16"
        )
        self.assertEqual(pre_cfg["num_stages"], 1)
        self.assertLessEqual(pre_cfg["BLOCK_SIZE_M"], 64)
        self.assertEqual(pre_cfg["num_warps"], 4)

        # W4A16 MoE keeps block_shape-independent hints safe
        w4_cfg = get_dg2_fused_moe_config(
            m=8,
            num_experts=64,
            n=1408,
            k=2048,
            topk=8,
            dtype="int4_w4a16",
            block_shape=[0, 128],
        )
        self.assertEqual(w4_cfg["num_stages"], 1)
        self.assertEqual(w4_cfg["BLOCK_SIZE_M"], 16)

    def test_silu_and_mul_and_rotary_backend_gating(self) -> None:
        import torch
        from vllm_intel_a7x0.ops_routing import (
            select_rotary_backend,
            select_silu_and_mul_backend,
        )

        # Without _a7x0_C loaded -> falls back cleanly
        self.assertEqual(select_silu_and_mul_backend(1, 11008), "native_silu_mul")
        self.assertEqual(select_rotary_backend(1, 128, 128), "native_rope")

        torch.ops._a7x0_C = types.SimpleNamespace(
            esimd_silu_and_mul=lambda x, out: out,
            esimd_rotary_embedding=lambda pos, q, k, hs, cs, neox: None,
        )

        # Decode small M -> ESIMD
        self.assertEqual(select_silu_and_mul_backend(1, 11008), "a7x0_esimd_silu_mul")
        self.assertEqual(select_silu_and_mul_backend(8, 3072), "a7x0_esimd_silu_mul")
        self.assertEqual(select_silu_and_mul_backend(16, 3072), "native_silu_mul")
        self.assertEqual(
            select_silu_and_mul_backend(1, 3072, is_fp16=False), "native_silu_mul"
        )

        self.assertEqual(select_rotary_backend(4, 128, 128), "a7x0_esimd_rope")
        self.assertEqual(select_rotary_backend(4, 96, 96), "a7x0_esimd_rope")
        self.assertEqual(select_rotary_backend(9, 128, 128), "native_rope")
        self.assertEqual(select_rotary_backend(2, 512, 512), "native_rope")

        os.environ["VLLM_A7X0_ESIMD_ACT_ROPE"] = "0"
        self.assertEqual(select_silu_and_mul_backend(1, 4096), "native_silu_mul")
        self.assertEqual(select_rotary_backend(1, 128, 128), "native_rope")

    def test_build_scripts_and_setup_patch_consistency(self) -> None:
        build_sh = (ROOT_DIR / "scripts" / "build_a7x0.sh").read_text(encoding="utf-8")
        dockerfile = (ROOT_DIR / "docker" / "Dockerfile.a7x0").read_text(
            encoding="utf-8"
        )
        for text in (build_sh, dockerfile):
            self.assertIn("VLLM_XPU_ENABLE_XE2", text)
            self.assertIn("VLLM_XPU_ENABLE_XE3P", text)
            self.assertIn("BUILD_SYCL_TLA_KERNELS", text)
            self.assertIn("FA2_KERNELS_ENABLED", text)
            self.assertIn("GDN_KERNELS_ENABLED", text)
            self.assertIn("MQA_LOGITS_KERNELS_ENABLED", text)
            self.assertIn("MHC_KERNELS_ENABLED", text)


if __name__ == "__main__":
    unittest.main()
