# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 9: DG2 FP8/MXFP4/MXFP8 linear & MoE quantization guards."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
import sys
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "python"))
sys.path.insert(0, str(ROOT_DIR / "tests"))

from _mock_env import FakeXPUProps, install_mock_torch_and_vllm  # noqa: E402


class _MockA7X0Platform:
    @classmethod
    def is_xpu(cls) -> bool:
        return True

    @classmethod
    def supports_fp8(cls) -> bool:
        return False

    @classmethod
    def is_xe_hpg(cls) -> bool:
        return True

    @classmethod
    def supports_sycl_tla(cls) -> bool:
        return False


class _MockXe2XPUPlatform:
    @classmethod
    def is_xpu(cls) -> bool:
        return True

    @classmethod
    def supports_fp8(cls) -> bool:
        return True

    @classmethod
    def is_xe_hpg(cls) -> bool:
        return False

    @classmethod
    def supports_sycl_tla(cls) -> bool:
        return True


def _build_quant_stub_modules():
    """Construct minimal in-memory stubs mimicking upstream vLLM linear/MoE modules."""
    import vllm.platforms as platforms_pkg

    class Fp8MoeBackend(Enum):
        TRITON = "TRITON"
        XPU = "XPU"

    class Mxfp4MoeBackend(Enum):
        XPU = "XPU"
        EMULATION = "EMULATION"

    smm_xpu = types.ModuleType("vllm.model_executor.kernels.linear.scaled_mm.xpu")

    class XPUW8A8FP8LinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            if not platforms_pkg.current_platform.is_xpu():
                return False, "XPU only"
            return True, None

    class XPUW8A16FP8LinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            if not platforms_pkg.current_platform.is_xpu():
                return False, "XPU only"
            return True, None

    class XPUFp8BlockScaledMMKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            if not platforms_pkg.current_platform.is_xpu():
                return False, "XPU only"
            return True, None

    smm_xpu.XPUW8A8FP8LinearKernel = XPUW8A8FP8LinearKernel
    smm_xpu.XPUW8A16FP8LinearKernel = XPUW8A16FP8LinearKernel
    smm_xpu.XPUFp8BlockScaledMMKernel = XPUFp8BlockScaledMMKernel

    smm_pt = types.ModuleType("vllm.model_executor.kernels.linear.scaled_mm.pytorch")

    def _supports_torch_fp8_scaled_mm():
        return bool(platforms_pkg.current_platform.is_xpu())

    class BlockWiseTorchFP8ScaledMMLinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            if platforms_pkg.current_platform.is_xpu():
                return True, None
            return False, "not XPU"

    smm_pt._supports_torch_fp8_scaled_mm = _supports_torch_fp8_scaled_mm
    smm_pt.BlockWiseTorchFP8ScaledMMLinearKernel = BlockWiseTorchFP8ScaledMMLinearKernel

    smm_triton = types.ModuleType("vllm.model_executor.kernels.linear.scaled_mm.triton")

    class TritonFp8BlockScaledMMKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            return (True, None) if platforms_pkg.current_platform.is_xpu() else (False, "")

    smm_triton.TritonFp8BlockScaledMMKernel = TritonFp8BlockScaledMMKernel

    mxfp4_xpu = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.xpu")

    class XPUMxFp4LinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            return (True, None) if platforms_pkg.current_platform.is_xpu() else (False, "")

    mxfp4_xpu.XPUMxFp4LinearKernel = XPUMxFp4LinearKernel

    mxfp4_pt = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.pytorch")

    class TorchMxFp4LinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            return (True, None) if platforms_pkg.current_platform.is_xpu() else (False, "")

    mxfp4_pt.TorchMxFp4LinearKernel = TorchMxFp4LinearKernel

    mxfp8_xpu = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.xpu")

    class XPUMxFp8LinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            return (True, None) if platforms_pkg.current_platform.is_xpu() else (False, "")

    mxfp8_xpu.XPUMxFp8LinearKernel = XPUMxFp8LinearKernel

    mxfp8_pt = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.pytorch")

    class TorchMxFp8LinearKernel:
        @classmethod
        def is_supported(cls, compute_capability=None):
            return (True, None) if platforms_pkg.current_platform.is_xpu() else (False, "")

    mxfp8_pt.TorchMxFp8LinearKernel = TorchMxFp8LinearKernel

    xpu_moe = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.experts.xpu_moe"
    )

    class XPUExperts:
        @staticmethod
        def _supports_current_device():
            return bool(platforms_pkg.current_platform.is_xpu())

    xpu_moe.XPUExperts = XPUExperts

    moe_fp8 = types.ModuleType("vllm.model_executor.layers.fused_moe.oracle.fp8")
    moe_fp8.Fp8MoeBackend = Fp8MoeBackend

    def _fp8_get_priority_backends(moe_config, weight_key, activation_key):
        backends = [Fp8MoeBackend.TRITON, Fp8MoeBackend.XPU]
        if platforms_pkg.current_platform.is_xpu():
            backends.insert(0, backends.pop(backends.index(Fp8MoeBackend.XPU)))
        return backends

    moe_fp8._get_priority_backends = _fp8_get_priority_backends

    class WNA16MoEBackend(Enum):
        XPU = "XPU"
        TRITON = "TRITON"

    moe_wna16 = types.ModuleType("vllm.model_executor.layers.fused_moe.oracle.int_wna16")
    moe_wna16.WNA16MoEBackend = WNA16MoEBackend
    moe_wna16._get_priority_backends = (
        lambda: [WNA16MoEBackend.XPU]
        if platforms_pkg.current_platform.is_xpu()
        else [WNA16MoEBackend.TRITON]
    )

    moe_mxfp4 = types.ModuleType("vllm.model_executor.layers.fused_moe.oracle.mxfp4")
    moe_mxfp4.Mxfp4MoeBackend = Mxfp4MoeBackend

    def _mxfp4_get_priority_backends():
        if platforms_pkg.current_platform.is_xpu():
            return [Mxfp4MoeBackend.XPU]
        return [Mxfp4MoeBackend.EMULATION]

    moe_mxfp4._get_priority_backends = _mxfp4_get_priority_backends
    moe_mxfp4._get_priority_backends_for_gpt_oss = _mxfp4_get_priority_backends
    moe_mxfp4.select_mxfp4_moe_backend = lambda cfg, activation_key=None: (
        Mxfp4MoeBackend.XPU,
        object,
    )

    stub_map = {
        "vllm.model_executor.kernels": types.ModuleType("vllm.model_executor.kernels"),
        "vllm.model_executor.kernels.linear": types.ModuleType(
            "vllm.model_executor.kernels.linear"
        ),
        "vllm.model_executor.kernels.linear.scaled_mm": types.ModuleType(
            "vllm.model_executor.kernels.linear.scaled_mm"
        ),
        "vllm.model_executor.kernels.linear.scaled_mm.xpu": smm_xpu,
        "vllm.model_executor.kernels.linear.scaled_mm.pytorch": smm_pt,
        "vllm.model_executor.kernels.linear.scaled_mm.triton": smm_triton,
        "vllm.model_executor.kernels.linear.mxfp4": types.ModuleType(
            "vllm.model_executor.kernels.linear.mxfp4"
        ),
        "vllm.model_executor.kernels.linear.mxfp4.xpu": mxfp4_xpu,
        "vllm.model_executor.kernels.linear.mxfp4.pytorch": mxfp4_pt,
        "vllm.model_executor.kernels.linear.mxfp8": types.ModuleType(
            "vllm.model_executor.kernels.linear.mxfp8"
        ),
        "vllm.model_executor.kernels.linear.mxfp8.xpu": mxfp8_xpu,
        "vllm.model_executor.kernels.linear.mxfp8.pytorch": mxfp8_pt,
        "vllm.model_executor.layers.fused_moe": types.ModuleType(
            "vllm.model_executor.layers.fused_moe"
        ),
        "vllm.model_executor.layers.fused_moe.experts": types.ModuleType(
            "vllm.model_executor.layers.fused_moe.experts"
        ),
        "vllm.model_executor.layers.fused_moe.experts.xpu_moe": xpu_moe,
        "vllm.model_executor.layers.fused_moe.oracle": types.ModuleType(
            "vllm.model_executor.layers.fused_moe.oracle"
        ),
        "vllm.model_executor.layers.fused_moe.oracle.fp8": moe_fp8,
        "vllm.model_executor.layers.fused_moe.oracle.int_wna16": moe_wna16,
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4": moe_mxfp4,
    }
    return stub_map


class TestA7X0QuantAndMoeOracleGuards(unittest.TestCase):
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
        self._saved_modules = {k: sys.modules.get(k) for k in _build_quant_stub_modules()}
        self._stubs = _build_quant_stub_modules()
        sys.modules.update(self._stubs)

        import vllm.platforms as platforms_pkg

        self._had_current_platform = hasattr(platforms_pkg, "current_platform")
        self._orig_current_platform = getattr(platforms_pkg, "current_platform", None)
        platforms_pkg.current_platform = _MockA7X0Platform

    def tearDown(self) -> None:
        import vllm.platforms as platforms_pkg

        if self._had_current_platform:
            platforms_pkg.current_platform = self._orig_current_platform
        elif hasattr(platforms_pkg, "current_platform"):
            delattr(platforms_pkg, "current_platform")

        for k, prev in self._saved_modules.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    def test_runtime_linear_and_moe_guards_block_dg2_and_preserve_xe2(self) -> None:
        import vllm.platforms as platforms_pkg
        from vllm_intel_a7x0.ops_routing import install_quant_and_moe_oracle_fallbacks

        install_quant_and_moe_oracle_fallbacks()
        # Verify calling a second time is cleanly idempotent
        install_quant_and_moe_oracle_fallbacks()

        smm_xpu = self._stubs["vllm.model_executor.kernels.linear.scaled_mm.xpu"]
        smm_pt = self._stubs["vllm.model_executor.kernels.linear.scaled_mm.pytorch"]
        smm_triton = self._stubs["vllm.model_executor.kernels.linear.scaled_mm.triton"]
        mxfp4_xpu = self._stubs["vllm.model_executor.kernels.linear.mxfp4.xpu"]
        mxfp4_pt = self._stubs["vllm.model_executor.kernels.linear.mxfp4.pytorch"]
        mxfp8_xpu = self._stubs["vllm.model_executor.kernels.linear.mxfp8.xpu"]
        mxfp8_pt = self._stubs["vllm.model_executor.kernels.linear.mxfp8.pytorch"]
        xpu_moe = self._stubs[
            "vllm.model_executor.layers.fused_moe.experts.xpu_moe"
        ]
        moe_fp8 = self._stubs["vllm.model_executor.layers.fused_moe.oracle.fp8"]
        moe_wna16 = self._stubs["vllm.model_executor.layers.fused_moe.oracle.int_wna16"]
        moe_mxfp4 = self._stubs["vllm.model_executor.layers.fused_moe.oracle.mxfp4"]

        # 1. On Arc A7X0 (DG2): W8A8 FP8, block FP8 (XPU/PyTorch/Triton), MXFP4, MXFP8 all report unsupported;
        #    XPUW8A16FP8LinearKernel stays enabled (oneDNN upconverts FP8->FP16).
        platforms_pkg.current_platform = _MockA7X0Platform
        for cls_obj in (
            smm_xpu.XPUW8A8FP8LinearKernel,
            smm_xpu.XPUFp8BlockScaledMMKernel,
            smm_pt.BlockWiseTorchFP8ScaledMMLinearKernel,
            smm_triton.TritonFp8BlockScaledMMKernel,
            mxfp4_xpu.XPUMxFp4LinearKernel,
            mxfp4_pt.TorchMxFp4LinearKernel,
            mxfp8_xpu.XPUMxFp8LinearKernel,
            mxfp8_pt.TorchMxFp8LinearKernel,
        ):
            ok, reason = cls_obj.is_supported()
            self.assertFalse(ok, msg=f"{cls_obj.__name__} must be False on DG2")
            self.assertIsNotNone(reason)
            self.assertIn("DG2", reason)

        self.assertFalse(smm_pt._supports_torch_fp8_scaled_mm())
        self.assertEqual(smm_xpu.XPUW8A16FP8LinearKernel.is_supported(), (True, None))
        self.assertFalse(xpu_moe.XPUExperts._supports_current_device())

        fp8_backends = moe_fp8._get_priority_backends(None, None, None)
        self.assertEqual(fp8_backends[0], moe_fp8.Fp8MoeBackend.TRITON)
        self.assertEqual(
            moe_wna16._get_priority_backends(),
            [moe_wna16.WNA16MoEBackend.TRITON],
        )
        self.assertEqual(
            moe_mxfp4._get_priority_backends(),
            [moe_mxfp4.Mxfp4MoeBackend.EMULATION],
        )
        self.assertEqual(
            moe_mxfp4._get_priority_backends_for_gpt_oss(),
            [moe_mxfp4.Mxfp4MoeBackend.EMULATION],
        )
        with self.assertRaises(ValueError):
            moe_mxfp4.select_mxfp4_moe_backend(None)

        # 2. On non-DG2 XPU (e.g. Xe2 / Battlemage): upstream paths stay untouched.
        platforms_pkg.current_platform = _MockXe2XPUPlatform
        for cls_obj in (
            smm_xpu.XPUW8A8FP8LinearKernel,
            smm_xpu.XPUFp8BlockScaledMMKernel,
            smm_pt.BlockWiseTorchFP8ScaledMMLinearKernel,
            smm_triton.TritonFp8BlockScaledMMKernel,
            mxfp4_xpu.XPUMxFp4LinearKernel,
            mxfp4_pt.TorchMxFp4LinearKernel,
            mxfp8_xpu.XPUMxFp8LinearKernel,
            mxfp8_pt.TorchMxFp8LinearKernel,
        ):
            self.assertEqual(
                cls_obj.is_supported(),
                (True, None),
                msg=f"{cls_obj.__name__} should stay True on Xe2",
            )

        self.assertTrue(smm_pt._supports_torch_fp8_scaled_mm())
        self.assertTrue(xpu_moe.XPUExperts._supports_current_device())
        self.assertEqual(
            moe_fp8._get_priority_backends(None, None, None)[0],
            moe_fp8.Fp8MoeBackend.XPU,
        )
        self.assertEqual(
            moe_wna16._get_priority_backends(),
            [moe_wna16.WNA16MoEBackend.XPU],
        )
        self.assertEqual(
            moe_mxfp4._get_priority_backends(),
            [moe_mxfp4.Mxfp4MoeBackend.XPU],
        )
        self.assertEqual(
            moe_mxfp4._get_priority_backends_for_gpt_oss(),
            [moe_mxfp4.Mxfp4MoeBackend.XPU],
        )
        self.assertEqual(
            moe_mxfp4.select_mxfp4_moe_backend(None)[0],
            moe_mxfp4.Mxfp4MoeBackend.XPU,
        )


if __name__ == "__main__":
    unittest.main()
