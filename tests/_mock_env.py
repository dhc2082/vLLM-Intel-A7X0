"""Shared mock helpers so unit tests run cleanly with or without real torch/vllm."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, IntEnum
import os
import sys
import types
from typing import Any


@dataclass
class FakeXPUProps:
    name: str
    total_memory: int
    max_compute_units: int


@contextmanager
def isolated_os_environ(overrides: dict[str, str] | None = None, *, clear_keys: tuple[str, ...] = ()):
    """Snapshot os.environ around a test block and restore exact state on exit."""
    saved = os.environ.copy()
    try:
        for k in clear_keys:
            os.environ.pop(k, None)
        if overrides:
            os.environ.update(overrides)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


_SHARED_STATE: dict[str, Any] = {
    "installed": False,
    "devices": [],
    "current_device": 0,
}


def _reset_shared_mock_state(state: dict[str, Any]) -> None:
    torch_mod = state["torch_mod"]
    if hasattr(torch_mod.ops, "_a7x0_C"):
        delattr(torch_mod.ops, "_a7x0_C")
    torch_mod.accelerator.get_memory_info = None
    if hasattr(torch_mod.xpu, "mem_get_info"):
        delattr(torch_mod.xpu, "mem_get_info")
    torch_mod.ops._C_cache_ops.getMemoryInfo = lambda dev: (0, 0)
    torch_mod.compiler.is_compiling = lambda: False

    sys.modules.update(state["modules"])

    custom_op_mod = state["custom_op_mod"]
    custom_op_mod.op_registry.clear()
    custom_op_mod.op_registry.update(state["orig_op_registry"])
    custom_op_mod.op_registry_oot.clear()

    state["envs_mod"].VLLM_BATCH_INVARIANT = False
    state["envs_mod"].VLLM_WEIGHT_OFFLOADING_DISABLE_UVA = False
    state["platforms_pkg"].current_platform = state["default_platform"]
    state["iface_mod"]._assigned_physical_gpu_ids = None

    for obj, attr, orig in state["restorables"]:
        setattr(obj, attr, orig)

    if "vllm_intel_a7x0.ops_routing" in sys.modules:
        sys.modules["vllm_intel_a7x0.ops_routing"]._ROUTING_REGISTERED = False


def install_mock_torch_and_vllm(devices: list[FakeXPUProps] | None = None) -> dict[str, Any]:
    """Install (or reset cleanly in-place) stub torch/vllm/vllm_xpu_kernels modules."""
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
        _reset_shared_mock_state(_SHARED_STATE)
        return _SHARED_STATE

    state = _SHARED_STATE

    # --- torch stub ---
    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.float32 = "torch.float32"
    torch_mod.float8_e4m3fn = "torch.float8_e4m3fn"
    torch_mod.uint8 = "torch.uint8"
    torch_mod.int32 = "torch.int32"
    torch_mod.int64 = "torch.int64"
    torch_mod.bool = "torch.bool"
    torch_mod.types = types.SimpleNamespace(Device=object)
    torch_mod.device = object
    torch_mod.no_grad = lambda: None
    torch_mod.compiler = types.SimpleNamespace(is_compiling=lambda: False)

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

    torch_nn_mod = types.ModuleType("torch.nn")
    torch_nn_mod.Module = object
    torch_nn_mod.Parameter = lambda t, requires_grad=False: t
    torch_nn_func_mod = types.ModuleType("torch.nn.functional")
    torch_nn_func_mod.linear = lambda x, w, b=None: None
    torch_nn_func_mod.pad = lambda t, pad, value=0: t
    torch_nn_mod.functional = torch_nn_func_mod
    torch_mod.nn = torch_nn_mod
    torch_mod.__path__ = []  # mark as package so `import torch.nn.functional` succeeds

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

    attn_backend_mod = types.ModuleType("vllm.v1.attention.backend")

    class AttentionType:
        DECODER = "decoder"
        ENCODER = "encoder"
        ENCODER_ONLY = "encoder_only"
        ENCODER_DECODER = "encoder_decoder"

    attn_backend_mod.AttentionType = AttentionType

    kv_iface_mod = types.ModuleType("vllm.v1.kv_cache_interface")

    class KVQuantMode(IntEnum):
        NONE = 0
        FP8_PER_TENSOR = 1

    kv_iface_mod.KVQuantMode = KVQuantMode

    triton_attn_mod = types.ModuleType("vllm.v1.attention.backends.triton_attn")

    class TritonAttentionMetadata:
        pass

    class TritonAttentionImpl:
        def __init__(self) -> None:
            self.attn_type = AttentionType.DECODER
            self._kv_quant_mode = KVQuantMode.NONE
            self.chunk_lookback = -1
            self.head_size = 128
            self.head_size_v = 128
            self.alibi_slopes = None
            self.sinks = None
            self.sliding_window = (-1, -1)
            self.scale = None
            self.logits_soft_cap = 0.0

        def forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=None,
            output_block_scale=None,
        ):
            return ("triton_fallback", output)

    class TritonAttentionBackend:
        @staticmethod
        def get_name() -> str:
            return "TRITON_ATTN"

        @staticmethod
        def get_impl_cls():
            return TritonAttentionImpl

    triton_attn_mod.TritonAttentionMetadata = TritonAttentionMetadata
    triton_attn_mod.TritonAttentionImpl = TritonAttentionImpl
    triton_attn_mod.TritonAttentionBackend = TritonAttentionBackend

    iface_mod = types.ModuleType("vllm.platforms.interface")
    iface_mod._assigned_physical_gpu_ids = None
    iface_mod.get_assigned_physical_gpu_ids = lambda: iface_mod._assigned_physical_gpu_ids
    iface_mod.set_assigned_physical_gpu_ids = lambda ids: setattr(
        iface_mod, "_assigned_physical_gpu_ids", ids
    )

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
    orig_supports_xpu_graph = lambda: True  # noqa: E731
    torch_utils_mod.supports_xpu_graph = orig_supports_xpu_graph

    xpu_runner_mod = types.ModuleType("vllm.v1.worker.xpu_model_runner")
    xpu_runner_mod.supports_xpu_graph = orig_supports_xpu_graph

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
        def is_xpu(cls) -> bool:
            return True

        @classmethod
        def device_count(cls) -> int:
            return torch_mod.xpu.device_count()

        @classmethod
        def logical_device_id_to_visible_device_id(cls, device_id: int) -> int:
            return int(device_id)

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return torch_mod.xpu.get_device_name(device_id)

        @classmethod
        def supports_fp8(cls) -> bool:
            return True

        @classmethod
        def check_and_update_config(cls, vllm_config) -> None:
            os.environ["UCX_MEMTYPE_CACHE"] = "n"
            if "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ:
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    xpu_mod.XPUPlatform = XPUPlatform

    class _DefaultMockPlatform(XPUPlatform):
        @classmethod
        def is_xpu(cls) -> bool:
            return True

        @classmethod
        def is_xe_hpg(cls) -> bool:
            return True

        @classmethod
        def supports_fp8(cls) -> bool:
            return False

        @classmethod
        def supports_sycl_tla(cls) -> bool:
            return False

    platforms_pkg.current_platform = _DefaultMockPlatform

    custom_op_mod = types.ModuleType("vllm.model_executor.custom_op")
    op_registry: dict[str, Any] = {}
    op_registry_oot: dict[str, Any] = {}

    class PluggableLayer:
        def __new__(cls, *args, **kwargs):
            target = op_registry_oot.get(cls.__name__, cls)
            return super().__new__(target)

        @classmethod
        def register(cls, name: str):
            def decorator(op_cls):
                op_cls.name = name
                op_registry[name] = op_cls
                return op_cls

            return decorator

        @classmethod
        def register_oot(cls, _decorated=None, name: str | None = None):
            def decorator(layer_cls):
                reg_name = name if name is not None else cls.__name__
                layer_cls.name = reg_name
                op_registry_oot[reg_name] = layer_cls
                return layer_cls

            return decorator(_decorated) if _decorated is not None else decorator

    class CustomOp:
        def __new__(cls, *args, **kwargs):
            target = op_registry_oot.get(cls.__name__, cls)
            return super().__new__(target)

        def __init__(self, *, enforce_enable: bool = False, compile_native: bool = False):
            self._enforce_enable = enforce_enable
            self._forward_method = self.forward_xpu

        def forward(self, *args, **kwargs):
            return self._forward_method(*args, **kwargs)

        def forward_native(self, *args, **kwargs):
            raise NotImplementedError

        def forward_xpu(self, *args, **kwargs):
            return self.forward_native(*args, **kwargs)

        @classmethod
        def register(cls, name: str, dynamic_arg_dims=None):
            def decorator(op_cls):
                op_cls.name = name
                op_cls._dynamic_arg_dims = dynamic_arg_dims
                op_registry[name] = op_cls
                return op_cls

            return decorator

        @classmethod
        def register_oot(cls, _decorated=None, name: str | None = None):
            def decorator(op_cls):
                reg_name = name if name is not None else cls.__name__
                op_cls.name = reg_name
                op_registry_oot[reg_name] = op_cls
                return op_cls

            return decorator(_decorated) if _decorated is not None else decorator

    custom_op_mod.PluggableLayer = PluggableLayer
    custom_op_mod.CustomOp = CustomOp
    custom_op_mod.op_registry = op_registry
    custom_op_mod.op_registry_oot = op_registry_oot

    activation_mod = types.ModuleType("vllm.model_executor.layers.activation")

    @CustomOp.register("silu_and_mul")
    class SiluAndMul(CustomOp):
        def __init__(self, *, compile_native: bool = True) -> None:
            super().__init__(compile_native=compile_native)

        def forward_native(self, x):
            return ("native_silu_and_mul", x)

        def forward_xpu(self, x):
            return ("xpu_silu_and_mul", x)

    activation_mod.SiluAndMul = SiluAndMul

    layernorm_mod = types.ModuleType("vllm.model_executor.layers.layernorm")

    @CustomOp.register("rms_norm")
    class RMSNorm(CustomOp):
        def __init__(
            self,
            hidden_size: int = 16,
            eps: float = 1e-6,
            var_hidden_size: int | None = None,
            has_weight: bool = True,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.variance_epsilon = eps
            self.variance_size_override = (
                None if var_hidden_size == hidden_size else var_hidden_size
            )
            self.has_weight = has_weight
            self.weight = types.SimpleNamespace(data=None)
            self.pass_weight = has_weight
            self.pass_weight_add = has_weight

        def forward_native(self, x, residual=None):
            return ("native_rms_norm", x, residual)

        def forward_xpu(self, x, residual=None):
            return ("xpu_rms_norm", x, residual)

    layernorm_mod.RMSNorm = RMSNorm

    rope_base_mod = types.ModuleType("vllm.model_executor.layers.rotary_embedding.base")

    @CustomOp.register("rotary_embedding")
    class RotaryEmbeddingBase(CustomOp):
        def __init__(
            self,
            head_size: int = 128,
            rotary_dim: int = 128,
            max_position_embeddings: int = 4096,
            base: float = 10000.0,
            is_neox_style: bool = True,
            dtype: Any = None,
            cos_sin_cache: Any = None,
        ) -> None:
            super().__init__()
            self.head_size = head_size
            self.rotary_dim = rotary_dim
            self.max_position_embeddings = max_position_embeddings
            self.base = base
            self.is_neox_style = is_neox_style
            self.dtype = dtype
            self.cos_sin_cache = cos_sin_cache

        def _match_cos_sin_cache_dtype(self, query):
            return self.cos_sin_cache

        def forward_xpu(self, positions, query, key=None):
            return ("orig_rope_xpu", positions, query, key)

    class RotaryEmbedding(RotaryEmbeddingBase):
        pass

    rope_base_mod.RotaryEmbeddingBase = RotaryEmbeddingBase
    rope_base_mod.RotaryEmbedding = RotaryEmbedding

    layer_utils_mod = types.ModuleType("vllm.model_executor.layers.utils")

    def orig_dispatch_unquantized_gemm(linear_backend: str = "auto"):
        return "orig_unquantized_gemm"

    layer_utils_mod.dispatch_unquantized_gemm = orig_dispatch_unquantized_gemm

    mp_xpu_mod = types.ModuleType("vllm.model_executor.kernels.linear.mixed_precision.xpu")

    class XPUwNa16LinearKernel:
        def __init__(self, group_size: int = 128, zero_points: bool = True) -> None:
            self.config = types.SimpleNamespace(
                group_size=group_size, zero_points=zero_points
            )

        def _get_weight_params(self, layer):
            return (layer.w_q, layer.w_s, layer.w_zp)

        def process_weights_after_loading(self, layer):
            layer._orig_processed = True

        def apply_weights(self, layer, x, bias=None):
            return ("orig_wna16", x, bias)

    orig_wna16_process = XPUwNa16LinearKernel.process_weights_after_loading
    orig_wna16_apply = XPUwNa16LinearKernel.apply_weights
    mp_xpu_mod.XPUwNa16LinearKernel = XPUwNa16LinearKernel

    smm_xpu_mod = types.ModuleType("vllm.model_executor.kernels.linear.scaled_mm.xpu")

    class XPUW8A8FP8LinearKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    class XPUFp8BlockScaledMMKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    smm_xpu_mod.XPUW8A8FP8LinearKernel = XPUW8A8FP8LinearKernel
    smm_xpu_mod.XPUFp8BlockScaledMMKernel = XPUFp8BlockScaledMMKernel

    smm_pt_mod = types.ModuleType("vllm.model_executor.kernels.linear.scaled_mm.pytorch")
    orig_supports_pt_fp8 = lambda: True  # noqa: E731

    class BlockWiseTorchFP8ScaledMMLinearKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    smm_pt_mod._supports_torch_fp8_scaled_mm = orig_supports_pt_fp8
    smm_pt_mod.BlockWiseTorchFP8ScaledMMLinearKernel = BlockWiseTorchFP8ScaledMMLinearKernel

    smm_triton_mod = types.ModuleType("vllm.model_executor.kernels.linear.scaled_mm.triton")

    class TritonFp8BlockScaledMMKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    smm_triton_mod.TritonFp8BlockScaledMMKernel = TritonFp8BlockScaledMMKernel

    mxfp4_xpu_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.xpu")

    class XPUMxFp4LinearKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    mxfp4_xpu_mod.XPUMxFp4LinearKernel = XPUMxFp4LinearKernel

    mxfp4_pt_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.pytorch")

    class TorchMxFp4LinearKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    mxfp4_pt_mod.TorchMxFp4LinearKernel = TorchMxFp4LinearKernel

    mxfp8_xpu_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.xpu")

    class XPUMxFp8LinearKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    mxfp8_xpu_mod.XPUMxFp8LinearKernel = XPUMxFp8LinearKernel

    mxfp8_pt_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.pytorch")

    class TorchMxFp8LinearKernel:
        @classmethod
        def is_supported(cls, *a, **kw):
            return True, None

    mxfp8_pt_mod.TorchMxFp8LinearKernel = TorchMxFp8LinearKernel

    xpu_moe_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.experts.xpu_moe")

    class XPUExperts:
        @staticmethod
        def _supports_current_device() -> bool:
            return True

    xpu_moe_mod.XPUExperts = XPUExperts

    triton_moe_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.experts.triton_moe")

    class TritonExperts:
        pass

    triton_moe_mod.TritonExperts = TritonExperts

    moe_fp8_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.oracle.fp8")

    class Fp8MoeBackend(Enum):
        XPU = "XPU"
        TRITON = "TRITON"

    orig_fp8_prio = lambda moe_config, weight_key, activation_key: [  # noqa: E731
        Fp8MoeBackend.XPU,
        Fp8MoeBackend.TRITON,
    ]
    moe_fp8_mod.Fp8MoeBackend = Fp8MoeBackend
    moe_fp8_mod._get_priority_backends = orig_fp8_prio

    moe_wna16_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.oracle.int_wna16")

    class WNA16MoEBackend(Enum):
        XPU = "XPU"
        TRITON = "TRITON"

    orig_wna16_prio = lambda: [WNA16MoEBackend.XPU, WNA16MoEBackend.TRITON]  # noqa: E731
    moe_wna16_mod.WNA16MoEBackend = WNA16MoEBackend
    moe_wna16_mod._get_priority_backends = orig_wna16_prio

    moe_mxfp4_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.oracle.mxfp4")

    class Mxfp4MoeBackend(Enum):
        XPU = "XPU"
        TRITON = "TRITON"
        EMULATION = "EMULATION"

    orig_mxfp4_prio = lambda: [Mxfp4MoeBackend.XPU, Mxfp4MoeBackend.EMULATION]  # noqa: E731
    orig_gpt_oss_prio = lambda: [Mxfp4MoeBackend.XPU, Mxfp4MoeBackend.EMULATION]  # noqa: E731
    orig_select_mxfp4 = lambda config, activation_key=None: (  # noqa: E731
        Mxfp4MoeBackend.XPU,
        XPUExperts,
    )
    moe_mxfp4_mod.Mxfp4MoeBackend = Mxfp4MoeBackend
    moe_mxfp4_mod._get_priority_backends = orig_mxfp4_prio
    moe_mxfp4_mod._get_priority_backends_for_gpt_oss = orig_gpt_oss_prio
    moe_mxfp4_mod.select_mxfp4_moe_backend = orig_select_mxfp4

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
        "vllm.v1.kv_cache_interface": kv_iface_mod,
        "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backend": attn_backend_mod,
        "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.v1.attention.backends.triton_attn": triton_attn_mod,
        "vllm.v1.worker": types.ModuleType("vllm.v1.worker"),
        "vllm.v1.worker.xpu_model_runner": xpu_runner_mod,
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
        "vllm.model_executor.layers.activation": activation_mod,
        "vllm.model_executor.layers.layernorm": layernorm_mod,
        "vllm.model_executor.layers.utils": layer_utils_mod,
        "vllm.model_executor.layers.rotary_embedding": types.ModuleType(
            "vllm.model_executor.layers.rotary_embedding"
        ),
        "vllm.model_executor.layers.rotary_embedding.base": rope_base_mod,
        "vllm.model_executor.layers.mamba": types.ModuleType(
            "vllm.model_executor.layers.mamba"
        ),
        "vllm.model_executor.layers.mamba.gdn": types.ModuleType(
            "vllm.model_executor.layers.mamba.gdn"
        ),
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": gdn_mod,
        "vllm.model_executor.layers.fused_moe": types.ModuleType(
            "vllm.model_executor.layers.fused_moe"
        ),
        "vllm.model_executor.layers.fused_moe.experts": types.ModuleType(
            "vllm.model_executor.layers.fused_moe.experts"
        ),
        "vllm.model_executor.layers.fused_moe.experts.xpu_moe": xpu_moe_mod,
        "vllm.model_executor.layers.fused_moe.experts.triton_moe": triton_moe_mod,
        "vllm.model_executor.layers.fused_moe.oracle": types.ModuleType(
            "vllm.model_executor.layers.fused_moe.oracle"
        ),
        "vllm.model_executor.layers.fused_moe.oracle.fp8": moe_fp8_mod,
        "vllm.model_executor.layers.fused_moe.oracle.int_wna16": moe_wna16_mod,
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4": moe_mxfp4_mod,
        "vllm.model_executor.kernels": types.ModuleType("vllm.model_executor.kernels"),
        "vllm.model_executor.kernels.linear": types.ModuleType(
            "vllm.model_executor.kernels.linear"
        ),
        "vllm.model_executor.kernels.linear.mixed_precision": types.ModuleType(
            "vllm.model_executor.kernels.linear.mixed_precision"
        ),
        "vllm.model_executor.kernels.linear.mixed_precision.xpu": mp_xpu_mod,
        "vllm.model_executor.kernels.linear.scaled_mm": types.ModuleType(
            "vllm.model_executor.kernels.linear.scaled_mm"
        ),
        "vllm.model_executor.kernels.linear.scaled_mm.xpu": smm_xpu_mod,
        "vllm.model_executor.kernels.linear.scaled_mm.pytorch": smm_pt_mod,
        "vllm.model_executor.kernels.linear.scaled_mm.triton": smm_triton_mod,
        "vllm.model_executor.kernels.linear.mxfp4": types.ModuleType(
            "vllm.model_executor.kernels.linear.mxfp4"
        ),
        "vllm.model_executor.kernels.linear.mxfp4.xpu": mxfp4_xpu_mod,
        "vllm.model_executor.kernels.linear.mxfp4.pytorch": mxfp4_pt_mod,
        "vllm.model_executor.kernels.linear.mxfp8": types.ModuleType(
            "vllm.model_executor.kernels.linear.mxfp8"
        ),
        "vllm.model_executor.kernels.linear.mxfp8.xpu": mxfp8_xpu_mod,
        "vllm.model_executor.kernels.linear.mxfp8.pytorch": mxfp8_pt_mod,
    }
    sys.modules.update(modules)

    restorables = [
        (layer_utils_mod, "dispatch_unquantized_gemm", orig_dispatch_unquantized_gemm),
        (XPUwNa16LinearKernel, "process_weights_after_loading", orig_wna16_process),
        (XPUwNa16LinearKernel, "apply_weights", orig_wna16_apply),
        (torch_utils_mod, "supports_xpu_graph", orig_supports_xpu_graph),
        (xpu_runner_mod, "supports_xpu_graph", orig_supports_xpu_graph),
        (RotaryEmbeddingBase, "forward_xpu", RotaryEmbeddingBase.forward_xpu),
        (RotaryEmbedding, "forward_xpu", RotaryEmbedding.forward_xpu),
        (XPUW8A8FP8LinearKernel, "is_supported", XPUW8A8FP8LinearKernel.is_supported),
        (XPUFp8BlockScaledMMKernel, "is_supported", XPUFp8BlockScaledMMKernel.is_supported),
        (smm_pt_mod, "_supports_torch_fp8_scaled_mm", orig_supports_pt_fp8),
        (BlockWiseTorchFP8ScaledMMLinearKernel, "is_supported", BlockWiseTorchFP8ScaledMMLinearKernel.is_supported),
        (TritonFp8BlockScaledMMKernel, "is_supported", TritonFp8BlockScaledMMKernel.is_supported),
        (XPUMxFp4LinearKernel, "is_supported", XPUMxFp4LinearKernel.is_supported),
        (TorchMxFp4LinearKernel, "is_supported", TorchMxFp4LinearKernel.is_supported),
        (XPUMxFp8LinearKernel, "is_supported", XPUMxFp8LinearKernel.is_supported),
        (TorchMxFp8LinearKernel, "is_supported", TorchMxFp8LinearKernel.is_supported),
        (XPUExperts, "_supports_current_device", XPUExperts._supports_current_device),
        (moe_fp8_mod, "_get_priority_backends", orig_fp8_prio),
        (moe_wna16_mod, "_get_priority_backends", orig_wna16_prio),
        (moe_mxfp4_mod, "_get_priority_backends", orig_mxfp4_prio),
        (moe_mxfp4_mod, "_get_priority_backends_for_gpt_oss", orig_gpt_oss_prio),
        (moe_mxfp4_mod, "select_mxfp4_moe_backend", orig_select_mxfp4),
    ]

    state.update(
        {
            "installed": True,
            "torch_mod": torch_mod,
            "modules": modules,
            "custom_op_mod": custom_op_mod,
            "orig_op_registry": dict(op_registry),
            "envs_mod": envs_mod,
            "platforms_pkg": platforms_pkg,
            "iface_mod": iface_mod,
            "default_platform": _DefaultMockPlatform,
            "restorables": restorables,
        }
    )
    if "vllm_intel_a7x0.ops_routing" in sys.modules:
        sys.modules["vllm_intel_a7x0.ops_routing"]._ROUTING_REGISTERED = False
    return state
