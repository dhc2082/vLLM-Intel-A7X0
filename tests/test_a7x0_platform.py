import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


class TestArcA7X0Platform(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = dict(os.environ)
        self.state = install_mock_torch_and_vllm()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_plugin_activates_only_on_a7x0(self) -> None:
        from vllm_intel_a7x0.plugins import a7x0_platform_plugin

        self.assertEqual(
            a7x0_platform_plugin(), "vllm_intel_a7x0.platform.ArcA7X0Platform"
        )

        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) B580 Graphics", 12 * 1024**3, 160)
        ]
        self.assertIsNone(a7x0_platform_plugin())

        os.environ["VLLM_A7X0_FORCE_ENABLE"] = "1"
        self.assertEqual(
            a7x0_platform_plugin(), "vllm_intel_a7x0.platform.ArcA7X0Platform"
        )

    def test_capabilities_and_dtype_enforcement_on_a770_and_a750(self) -> None:
        import torch
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        self.assertTrue(ArcA7X0Platform.is_xe_hpg())
        self.assertFalse(ArcA7X0Platform.supports_fp8())
        self.assertFalse(ArcA7X0Platform.supports_sycl_tla())
        self.assertFalse(ArcA7X0Platform.supports_triton_2d_block_io())
        self.assertNotIn("fp8", ArcA7X0Platform.supported_quantization)
        self.assertIn("awq", ArcA7X0Platform.supported_quantization)

        # Both A770 and A750 must reject bfloat16 in check_if_supports_dtype
        for sku_props in (
            FakeXPUProps("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3, 512),
            FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * 1024**3, 448),
        ):
            self.state["devices"] = [sku_props]
            with self.assertRaises(ValueError):
                ArcA7X0Platform.check_if_supports_dtype(torch.bfloat16)
            ArcA7X0Platform.check_if_supports_dtype(torch.float16)

    def test_workgroup_config_reflects_a750_vs_a770(self) -> None:
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        a770_cfg = ArcA7X0Platform.get_optimal_workgroup_config(0)
        self.assertEqual(a770_cfg["xe_cores"], 32)
        self.assertEqual(a770_cfg["max_compute_units"], 512)
        self.assertEqual(a770_cfg["is_full_die_a770"], 1)

        self.state["devices"] = [
            FakeXPUProps("Intel(R) Arc(TM) A750 Graphics", 8 * 1024**3, 448)
        ]
        a750_cfg = ArcA7X0Platform.get_optimal_workgroup_config(0)
        self.assertEqual(a750_cfg["xe_cores"], 28)
        self.assertEqual(a750_cfg["max_compute_units"], 448)
        self.assertEqual(a750_cfg["is_cut_die_a750"], 1)

    def test_check_and_update_config_coerces_bf16_and_sets_gdn_triton(self) -> None:
        import torch
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        os.environ.pop("VLLM_TRITON_USE_TD", None)
        os.environ.pop("VLLM_XPU_USE_SAMPLER_KERNEL", None)

        cfg = SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.bfloat16),
            additional_config=None,
            parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        )
        ArcA7X0Platform.check_and_update_config(cfg)

        self.assertEqual(cfg.model_config.dtype, torch.float16)
        self.assertEqual(cfg.additional_config["gdn_prefill_backend"], "triton")
        self.assertEqual(os.environ["VLLM_TRITON_USE_TD"], "0")
        self.assertEqual(os.environ["VLLM_XPU_USE_SAMPLER_KERNEL"], "0")

    def test_attention_backend_overrides_xe2_flash_attn(self) -> None:
        import torch
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        sel_std = SimpleNamespace(
            kv_cache_dtype="auto",
            use_sparse=False,
            use_mla=False,
            dtype=torch.float16,
        )
        self.assertEqual(
            ArcA7X0Platform.get_attn_backend_cls(None, sel_std),
            AttentionBackendEnum.TRITON_ATTN.get_path(),
        )
        self.assertEqual(
            ArcA7X0Platform.get_attn_backend_cls(
                AttentionBackendEnum.FLASH_ATTN, sel_std
            ),
            AttentionBackendEnum.TRITON_ATTN.get_path(),
        )
        self.assertEqual(
            ArcA7X0Platform.get_attn_backend_cls(
                AttentionBackendEnum.TORCH_SDPA, sel_std
            ),
            AttentionBackendEnum.TORCH_SDPA.get_path(),
        )

        sel_mla = SimpleNamespace(
            kv_cache_dtype="auto",
            use_sparse=False,
            use_mla=True,
            dtype=torch.float16,
        )
        self.assertEqual(
            ArcA7X0Platform.get_attn_backend_cls(
                AttentionBackendEnum.FLASH_ATTN_MLA, sel_mla
            ),
            AttentionBackendEnum.TRITON_MLA.get_path(),
        )

        sel_sparse = SimpleNamespace(
            kv_cache_dtype="auto",
            use_sparse=True,
            use_mla=False,
            dtype=torch.float16,
        )
        with self.assertRaises(ValueError):
            ArcA7X0Platform.get_attn_backend_cls(None, sel_sparse)

        self.assertEqual(
            ArcA7X0Platform.get_vit_attn_backend(
                64, torch.float16, AttentionBackendEnum.FLASH_ATTN
            ),
            AttentionBackendEnum.TRITON_ATTN,
        )

    def test_supported_dtypes_env_vars_and_quant_kv_fail_fast(self) -> None:
        import torch
        from vllm_intel_a7x0.platform import ArcA7X0Platform

        inst = ArcA7X0Platform()
        self.assertEqual(inst.supported_dtypes, [torch.float16, torch.float32])
        for req_env in (
            "ZE_ENABLE_PCI_ID_ORDERING",
            "ZE_AFFINITY_MASK",
            "CCL_ATL_TRANSPORT",
            "CCL_ZE_ENABLE",
            "CCL_ZE_IPC_EXCHANGE",
        ):
            self.assertIn(req_env, ArcA7X0Platform.additional_env_vars)

        for bad_quant in ("fp8", "mxfp4", "mxfp8", "gpt_oss_mxfp4"):
            with self.assertRaises(ValueError):
                ArcA7X0Platform.verify_quantization(bad_quant)

        # Reject fp8* and bfloat16 KV cache dtypes cleanly
        for bad_kv in ("fp8", "fp8_e4m3", "bfloat16"):
            cfg_bad_kv = SimpleNamespace(
                model_config=SimpleNamespace(dtype=torch.float16),
                cache_config=SimpleNamespace(cache_dtype=bad_kv),
                additional_config=None,
                parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
            )
            with self.assertRaises(ValueError):
                ArcA7X0Platform.check_and_update_config(cfg_bad_kv)

        # Reject INC MXFP4 & INC W4A8, preserve INC INT4 W4A16
        cfg_inc_mxfp = SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, quantization="inc"),
            quant_config=SimpleNamespace(
                get_name=lambda: "inc",
                data_type="mx_fp",
                packing_format="auto_round:llm_compressor",
                weight_bits=4,
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            additional_config=None,
            parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        )
        with self.assertRaises(ValueError):
            ArcA7X0Platform.check_and_update_config(cfg_inc_mxfp)

        os.environ["VLLM_XPU_INC_WNA16_BACKEND"] = "w4a8"
        cfg_inc_w4a8 = SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, quantization="inc"),
            quant_config=SimpleNamespace(
                get_name=lambda: "inc",
                data_type="int",
                packing_format="auto_round:auto_gptq",
                weight_bits=4,
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            additional_config=None,
            parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        )
        with self.assertRaises(ValueError):
            ArcA7X0Platform.check_and_update_config(cfg_inc_w4a8)
        os.environ.pop("VLLM_XPU_INC_WNA16_BACKEND", None)
        ArcA7X0Platform.check_and_update_config(cfg_inc_w4a8)

        # Preserve compressed-tensors static per-tensor/channel FP8 W8A16, reject W8A8/block-FP8
        cfg_ct_w8a16 = SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, quantization="compressed-tensors", is_moe=False),
            quant_config=SimpleNamespace(
                get_name=lambda: "compressed-tensors",
                kv_cache_scheme=None,
                quant_format="float-quantized",
                target_scheme_map={
                    "Linear": {
                        "format": "float-quantized",
                        "weights": SimpleNamespace(type="float", num_bits=8, strategy="channel", block_structure=None),
                        "input_activations": None,
                    }
                },
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            additional_config=None,
            parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        )
        ArcA7X0Platform.check_and_update_config(cfg_ct_w8a16)

        cfg_ct_w8a8 = SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, quantization="compressed-tensors", is_moe=False),
            quant_config=SimpleNamespace(
                get_name=lambda: "compressed-tensors",
                kv_cache_scheme=None,
                quant_format="fp8-quantized",
                target_scheme_map={
                    "Linear": {
                        "format": "fp8-quantized",
                        "weights": SimpleNamespace(type="float", num_bits=8, strategy="tensor", block_structure=None),
                        "input_activations": SimpleNamespace(type="float", num_bits=8, strategy="tensor"),
                    }
                },
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            additional_config=None,
            parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        )
        with self.assertRaises(ValueError):
            ArcA7X0Platform.check_and_update_config(cfg_ct_w8a8)

        # Hardened memory accounting: rejects bool/non-xpu, preserves genuine free==0 with total>0
        orig_acc_get_mem = getattr(torch.accelerator, "get_memory_info", None)
        torch.accelerator.get_memory_info = lambda dev=None: (0, 16 * 1024**3)
        mem_calls = 0

        def _fake_mem_get_info(idx=0):
            nonlocal mem_calls
            mem_calls += 1
            return (12 * 1024**3, 16 * 1024**3)

        torch.xpu.mem_get_info = _fake_mem_get_info
        try:
            from vllm_intel_a7x0.platform import install_a7x0_memory_accounting

            install_a7x0_memory_accounting()
            free, total = torch.accelerator.get_memory_info(0)
            self.assertEqual((free, total), (0, 16 * 1024**3))
            self.assertEqual(mem_calls, 1)
            with self.assertRaises(TypeError):
                torch.accelerator.get_memory_info(True)
            with self.assertRaises(RuntimeError):
                torch.accelerator.get_memory_info("cuda:0")
        finally:
            torch.accelerator.get_memory_info = orig_acc_get_mem
            if hasattr(torch.xpu, "mem_get_info"):
                delattr(torch.xpu, "mem_get_info")


if __name__ == "__main__":
    unittest.main()
