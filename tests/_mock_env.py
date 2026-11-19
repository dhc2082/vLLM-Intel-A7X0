"""Shared mock helpers so unit tests run cleanly with or without real torch/vllm."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import sys
import types
from typing import Any


@dataclass
class FakeXPUProps:
    name: str
    total_memory: int
    max_compute_units: int


_SHARED_STATE: dict[str, Any] = {
    "installed": False,
    "devices": [],
    "current_device": 0,
}


def install_mock_torch_and_vllm(devices: list[FakeXPUProps] | None = None) -> dict[str, Any]:
    """Install (or reset in-place) stub torch/vllm/vllm_xpu_kernels modules."""
    if devices is None:
        devices = [
            FakeXPUProps(
                name="Intel(R) Arc(TM) A770 Graphics",
                total_memory=16 * (1024**3),
                max_compute_units=512,
            )
        ]

    _SHARED_STATE["devices"] = list(devices)
    _SHARED_STATE["current_device"] = 0

    if _SHARED_STATE["installed"]:
        torch_mod = sys.modules["torch"]
        # Reset optional _a7x0_C attribute between tests
        if hasattr(torch_mod.ops, "_a7x0_C"):
            delattr(torch_mod.ops, "_a7x0_C")
        return _SHARED_STATE

    state = _SHARED_STATE

    # --- torch stub ---
    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float32 = "torch.float32"
    torch_mod.float8_e4m3fn = "torch.float8_e4m3fn"
    torch_mod.types = types.SimpleNamespace(Device=object)
    torch_mod.device = object
    torch_mod.no_grad = lambda: None

    xpu_ns = types.SimpleNamespace(
        is_available=lambda: len(state["devices"]) > 0,
        device_count=lambda: len(state["devices"]),
        current_device=lambda: state["current_device"],
        set_device=lambda d: state.__setitem__("current_device", int(d)),
        get_device_name=lambda idx=0: state["devices"][idx].name,
        get_device_properties=lambda idx=0: state["devices"][idx],
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda d=None: None,
        max_memory_allocated=lambda d=None: 0,
        manual_seed_all=lambda s: None,
    )
    torch_mod.xpu = xpu_ns
    torch_mod.accelerator = types.SimpleNamespace(get_memory_info=None)
    torch_mod.distributed = types.SimpleNamespace(is_xccl_available=lambda: True)
    torch_mod.ops = types.SimpleNamespace(
        _C_cache_ops=types.SimpleNamespace(getMemoryInfo=lambda dev: (0, 0))
    )

    # --- vllm_xpu_kernels stub ---
    xk_pkg = types.ModuleType("vllm_xpu_kernels")
    xk_pkg._C = types.ModuleType("vllm_xpu_kernels._C")
    xk_pkg._moe_C = types.ModuleType("vllm_xpu_kernels._moe_C")
    xk_pkg._xpu_C = types.ModuleType("vllm_xpu_kernels._xpu_C")

    # --- minimal vllm stubs ---
    vllm_pkg = types.ModuleType("vllm")

    class _FakeLogger:
        def info(self, *a, **kw):
            pass

        def info_once(self, *a, **kw):
            pass

        def warning(self, *a, **kw):
            pass

        def warning_once(self, *a, **kw):
            pass

        def debug(self, *a, **kw):
            pass

        def debug_once(self, *a, **kw):
            pass

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: _FakeLogger()

    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.VLLM_BATCH_INVARIANT = False
    envs_mod.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA = False

    class AttentionBackendEnum(Enum):
        FLASH_ATTN = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
        TRITON_ATTN = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
        TRITON_FLASH_ATTN = (
            "vllm.v1.attention.backends.triton_flash_attn.TritonFlashAttentionBackend"
        )
        TRITON_MLA = "vllm.v1.attention.backends.mla.triton_mla.TritonMLABackend"
        FLASH_ATTN_MLA = (
            "vllm.v1.attention.backends.mla.flashattn_mla.FlashAttnMLABackend"
        )
        XPU_MLA_SPARSE = (
            "vllm.v1.attention.backends.mla.xpu_mla_sparse.XPUMLASparseBackend"
        )
        TORCH_SDPA = "vllm.v1.attention.backends.torch_sdpa.TorchSDPABackend"
        TURBOQUANT = "vllm.v1.attention.backends.turboquant.TurboQuantBackend"

        def get_path(self) -> str:
            return self.value

    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = AttentionBackendEnum

    iface_mod = types.ModuleType("vllm.platforms.interface")

    class PlatformEnum(Enum):
        XPU = "xpu"

    class DeviceCapability:
        pass

    class Platform:
        @classmethod
        def check_and_update_config(cls, vllm_config):
            pass

    iface_mod.PlatformEnum = PlatformEnum
    iface_mod.DeviceCapability = DeviceCapability
    iface_mod.Platform = Platform

    config_mod = types.ModuleType("vllm.config")

    class CUDAGraphMode(Enum):
        NONE = 0

    config_mod.CUDAGraphMode = CUDAGraphMode
    config_mod.VllmConfig = object

    comp_cfg_mod = types.ModuleType("vllm.config.compilation")

    class CompilationMode(Enum):
        NONE = 0

    comp_cfg_mod.CompilationMode = CompilationMode

    torch_utils_mod = types.ModuleType("vllm.utils.torch_utils")
    torch_utils_mod.supports_xpu_graph = lambda: False

    platforms_pkg = types.ModuleType("vllm.platforms")
    xpu_mod = types.ModuleType("vllm.platforms.xpu")

    class XPUPlatform(Platform):
        _enum = PlatformEnum.XPU
        device_name = "xpu"
        device_type = "xpu"
        dispatch_key = "XPU"
        ray_device_key = "GPU"
        dist_backend = "xccl"
        device_control_env_var = "ZE_AFFINITY_MASK"
        supported_quantization = ["awq", "gptq", "fp8", "mxfp4"]

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return torch_mod.xpu.get_device_name(device_id)

        @classmethod
        def supports_fp8(cls) -> bool:
            return True

        @classmethod
        def check_and_update_config(cls, vllm_config) -> None:
            import os

            os.environ["UCX_MEMTYPE_CACHE"] = "n"
            if "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ:
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    xpu_mod.XPUPlatform = XPUPlatform

    custom_op_mod = types.ModuleType("vllm.model_executor.custom_op")
    op_registry_oot: dict[str, Any] = {}

    class PluggableLayer:
        def __new__(cls, *args, **kwargs):
            target = op_registry_oot.get(cls.__name__, cls)
            return super().__new__(target)

        @classmethod
        def register_oot(cls, _decorated=None, name: str | None = None):
            def decorator(layer_cls):
                reg_name = name or layer_cls.__name__
                op_registry_oot[reg_name] = layer_cls
                return layer_cls

            return decorator(_decorated) if _decorated is not None else decorator

    custom_op_mod.PluggableLayer = PluggableLayer
    custom_op_mod.op_registry_oot = op_registry_oot

    gdn_mod = types.ModuleType(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
    )

    class QwenGatedDeltaNetAttention(PluggableLayer):
        def __init__(self, backend: str = "sycl") -> None:
            self.gdn_xpu_backend = backend
            self._forward_method = self.forward_xpu

        def forward_xpu(self, *args, **kwargs):
            return ("xpu", self.gdn_xpu_backend)

        def forward_cuda(self, *args, **kwargs):
            return ("cuda_fla_triton",)

    gdn_mod.QwenGatedDeltaNetAttention = QwenGatedDeltaNetAttention

    torch_nn_mod = types.ModuleType("torch.nn")
    torch_nn_func_mod = types.ModuleType("torch.nn.functional")
    torch_nn_func_mod.linear = lambda x, w, b=None: None
    torch_nn_func_mod.pad = lambda t, pad, value=0: t
    torch_nn_mod.functional = torch_nn_func_mod
    torch_mod.nn = torch_nn_mod
    torch_mod.__path__ = []  # mark as package so `import torch.nn.functional` succeeds

    modules = {
        "torch": torch_mod,
        "torch.nn": torch_nn_mod,
        "torch.nn.functional": torch_nn_func_mod,
        "vllm_xpu_kernels": xk_pkg,
        "vllm_xpu_kernels._C": xk_pkg._C,
        "vllm_xpu_kernels._moe_C": xk_pkg._moe_C,
        "vllm_xpu_kernels._xpu_C": xk_pkg._xpu_C,
        "vllm": vllm_pkg,
        "vllm.logger": logger_mod,
        "vllm.envs": envs_mod,
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.platforms": platforms_pkg,
        "vllm.platforms.interface": iface_mod,
        "vllm.platforms.xpu": xpu_mod,
        "vllm.config": config_mod,
        "vllm.config.compilation": comp_cfg_mod,
        "vllm.utils": types.ModuleType("vllm.utils"),
        "vllm.utils.torch_utils": torch_utils_mod,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.custom_op": custom_op_mod,
        "vllm.model_executor.layers": types.ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.mamba": types.ModuleType(
            "vllm.model_executor.layers.mamba"
        ),
        "vllm.model_executor.layers.mamba.gdn": types.ModuleType(
            "vllm.model_executor.layers.mamba.gdn"
        ),
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": gdn_mod,
    }
    sys.modules.update(modules)
    state["installed"] = True
    return state
