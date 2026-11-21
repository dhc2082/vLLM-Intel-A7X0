"""vLLM Platform implementation tailored for Intel Arc A770 / A750 (DG2 / Xe-HPG)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.platforms.xpu import XPUPlatform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .device_detect import (
    A750_XE_CORES,
    A770_XE_CORES,
    XVES_PER_XE_CORE,
    classify_a7x0_device,
    get_a7x0_topology_info,
    is_arc_a7x0_name,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig

logger = init_logger(__name__)

_FLOAT16_NOT_SUPPORTED_MODELS = frozenset(
    {
        "gemma2",
        "gemma3",
        "gemma3_text",
        "glm4",
    }
)

_DG2_UNSUPPORTED_QUANT_METHODS = frozenset(
    {
        "fp8",
        "deepseek_v4_fp8",
        "mxfp4",
        "mxfp8",
        "fp8_per_tensor",
        "fp8_per_block",
        "fp8_per_channel",
        "gpt_oss_mxfp4",
        "modelopt",
        "modelopt_fp4",
        "modelopt_mxfp8",
        "online",
        "fp_quant",
    }
)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _norm_enum_or_str(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "value"):
        value = value.value
    return str(value).strip().lower().split(".")[-1]


def _parse_xpu_device_index(device: int | str | torch.device | None) -> int:
    if isinstance(device, bool):
        raise TypeError(
            f"device must be int, str, torch.device, or None, got {type(device)}"
        )
    if device is None:
        return (
            int(torch.xpu.current_device())
            if hasattr(torch, "xpu") and hasattr(torch.xpu, "current_device")
            else 0
        )
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"Invalid XPU device index: {device}")
        return device
    if isinstance(device, str):
        dev_str = device.strip()
        if dev_str == "xpu":
            return (
                int(torch.xpu.current_device())
                if hasattr(torch, "xpu") and hasattr(torch.xpu, "current_device")
                else 0
            )
        if dev_str.startswith("xpu:"):
            parts = dev_str.split(":")
            if len(parts) != 2 or not parts[1]:
                raise RuntimeError(f"Invalid XPU device string format: '{device}'")
            try:
                idx = int(parts[1])
            except ValueError as err:
                raise RuntimeError(
                    f"Invalid XPU device index in '{device}'"
                ) from err
            if idx < 0:
                raise ValueError(f"Invalid XPU device index: {idx}")
            return idx
        raise RuntimeError(f"Expected 'xpu' device string, got '{device}'")
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        if dev_type != "xpu":
            raise RuntimeError(f"Expected 'xpu' device, got '{dev_type}'")
        dev_index = getattr(device, "index", None)
        if dev_index is None:
            return (
                int(torch.xpu.current_device())
                if hasattr(torch, "xpu") and hasattr(torch.xpu, "current_device")
                else 0
            )
        if isinstance(dev_index, bool) or not isinstance(dev_index, int) or dev_index < 0:
            raise ValueError(f"Invalid XPU device index: {dev_index!r}")
        return dev_index
    raise TypeError(
        f"device must be int, str, torch.device, or None, got {type(device)}"
    )


def _is_valid_mem_pair(pair: Any) -> bool:
    return (
        isinstance(pair, (tuple, list))
        and len(pair) == 2
        and isinstance(pair[0], int)
        and not isinstance(pair[0], bool)
        and isinstance(pair[1], int)
        and not isinstance(pair[1], bool)
    )


def _query_xpu_torch_used_bytes(dev_idx: int) -> int:
    """Return PyTorch XPU allocator footprint (reserved >= allocated) on dev_idx."""
    torch_used = 0
    if hasattr(torch, "xpu"):
        for fn_name in ("memory_reserved", "memory_allocated"):
            fn = getattr(torch.xpu, fn_name, None)
            if callable(fn):
                try:
                    val = int(fn(dev_idx))
                    if val > torch_used:
                        torch_used = val
                except Exception:
                    pass
    return torch_used


def _clamp_free_with_torch_used(
    free: int, total: int, torch_used: int
) -> tuple[int, int]:
    """Ensure driver free telemetry never exceeds (total - PyTorch reserved/allocated).

    On Linux i915, Level Zero and torch.xpu.mem_get_info can continue reporting
    free == total even after multi-GiB weight loads; clamping per backend pair
    preserves relative headroom without double-counting when KMD tracks VRAM.
    """
    if total > 0 and torch_used > 0:
        free = min(free, max(0, total - torch_used))
    return free, total


def install_a7x0_memory_accounting() -> None:
    """Ensure torch.accelerator.get_memory_info returns conservative free & native total VRAM.

    On Arc A750 (8 GiB) and A770 (8/16 GiB), Level Zero getMemoryInfo totalSize
    excludes UMD headroom relative to torch.xpu.get_device_properties(dev).total_memory,
    and i915 can report free == total after PyTorch allocations. Clamping each source
    against (total - torch_used) and taking min(l0_free, native_free) aligns profiling.
    """
    orig_get_mem = getattr(torch.accelerator, "get_memory_info", None)
    if getattr(orig_get_mem, "_is_a7x0_wrapped", False):
        return

    def a7x0_get_mem_info(
        device: int | str | torch.device | None = None,
    ) -> tuple[int, int]:
        dev_idx = _parse_xpu_device_index(device)
        torch_used = _query_xpu_torch_used_bytes(dev_idx)

        orig_pair: tuple[int, int] | None = None
        orig_exc: Exception | None = None
        if callable(orig_get_mem):
            try:
                candidate = orig_get_mem(device)
                if _is_valid_mem_pair(candidate):
                    orig_pair = _clamp_free_with_torch_used(
                        int(candidate[0]), int(candidate[1]), torch_used
                    )
            except Exception as exc:
                orig_exc = exc

        if hasattr(torch, "xpu") and hasattr(torch.xpu, "mem_get_info"):
            native_free_raw, native_total_raw = torch.xpu.mem_get_info(dev_idx)
            native_free, native_total = _clamp_free_with_torch_used(
                int(native_free_raw), int(native_total_raw), torch_used
            )
            if orig_pair is not None and orig_pair[1] > 0:
                free, total = orig_pair
                if native_total > 0:
                    free = min(free, native_free) if native_free >= 0 else free
                    total = native_total
                return free, total
            if native_total > 0 or orig_pair is None:
                return native_free, native_total

        if orig_pair is not None:
            return orig_pair
        if orig_exc is not None:
            raise orig_exc
        if callable(orig_get_mem):
            raise RuntimeError(
                "torch.accelerator.get_memory_info returned invalid memory pair"
            )
        raise RuntimeError("No XPU memory query backend available")

    a7x0_get_mem_info._is_a7x0_wrapped = True  # type: ignore[attr-defined]
    torch.accelerator.get_memory_info = a7x0_get_mem_info


class ArcA7X0Platform(XPUPlatform):
    """Accelerator platform for Intel Arc A770 (32 Xe-cores) & A750 (28 Xe-cores).

    Overrides upstream XPUPlatform assumptions built around PVC / Xe2 (Battlemage):
    - Disables hardware FP8 / MXFP4 / MXFP8 (not supported in Xe-HPG XMX).
    - Disables fp64 Gumbel sampling (DG2 lacks hardware fp64 aspect).
    - Enforces float16 instead of bfloat16 across all A7X0 / DG2 cards.
    - Routes Attention / MLA away from Xe2/Xe3 SYCL-TLA kernels to Triton.
    - Disables Triton 2D block I/O tensor descriptors (SPV_INTEL_2d_block_io is Xe-HPC/Xe2+).
    - Routes Qwen GatedDeltaNet to FLA Triton and adapts MoE/W4A16/FP16 GEMV dispatch.
    """

    # Alchemist DG2 supports INT4/W4A16 via oneDNN & Triton, and static FP8 W8A16 via oneDNN
    supported_quantization: list[str] = [
        "awq",
        "gptq",
        "moe_wna16",
        "auto_awq",
        "auto_gptq",
        "inc",
        "compressed-tensors",
    ]

    additional_env_vars: list[str] = [
        "ZE_ENABLE_PCI_ID_ORDERING",
        "ZE_AFFINITY_MASK",
        "CCL_ATL_TRANSPORT",
        "CCL_ZE_ENABLE",
        "CCL_ZE_IPC_EXCHANGE",
        "VLLM_A7X0_FORCE_ENABLE",
        "VLLM_A7X0_AUTO_FP16",
        "VLLM_A7X0_USE_CUSTOM_ATTN",
        "VLLM_A7X0_ENABLE_ESIMD_GEMV",
        "VLLM_A7X0_ESIMD_RMSNORM",
        "VLLM_A7X0_PARALLEL_RMSNORM_SHAPES",
        "VLLM_A7X0_ESIMD_ACT_ROPE",
        "VLLM_A7X0_ESIMD_CUSTOM_OPS",
        "VLLM_A7X0_ENABLE_XPU_GRAPH",
        "VLLM_A7X0_STRICT_BACKEND",
        "VLLM_A7X0_CPU_PLE",
        "VLLM_A7X0_CPU_PLE_DTYPE",
        "VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET",
        "VLLM_A7X0_TRITON_PREFILL_CHUNK_Q",
        "VLLM_A7X0_PREFILL_SYNC_PER_CHUNK",
        "VLLM_A7X0_I915_MAX_BATCHED_TOKENS",
        "VLLM_A7X0_I915_ALLOW_ASYNC_SCHED",
    ]

    def __init__(self) -> None:
        super().__init__()
        install_a7x0_memory_accounting()

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.float32]

    @classmethod
    def is_xe_hpg(cls) -> bool:
        return True

    @classmethod
    def supports_sycl_tla(cls) -> bool:
        return False

    @classmethod
    def supports_triton_2d_block_io(cls) -> bool:
        return False

    @classmethod
    def supports_fp8(cls) -> bool:
        return False

    @classmethod
    def supports_fp64(cls) -> bool:
        return False

    @classmethod
    def verify_model_arch(cls, model_arch: str) -> None:
        if not model_arch:
            return
        norm = str(model_arch).strip().lower()
        if norm in _FLOAT16_NOT_SUPPORTED_MODELS or any(
            token in norm for token in ("gemma2", "gemma3", "glm4")
        ):
            logger.warning_once(
                "Model architecture '%s' is primarily validated for bfloat16 and may "
                "experience float16 overflow/NaNs on Intel Arc A7X0 (DG2).",
                model_arch,
            )

    @classmethod
    def verify_quantization(cls, quant: str) -> None:
        if not quant:
            return
        q_norm = str(quant).strip().lower()
        if q_norm in _DG2_UNSUPPORTED_QUANT_METHODS or (
            cls.supported_quantization and quant not in cls.supported_quantization
        ):
            raise ValueError(
                f"Quantization method {quant!r} is not supported on Intel Arc A7X0 "
                "(DG2 / Xe-HPG): DG2 lacks hardware FP8/FP4 XMX support. Supported "
                f"methods: {cls.supported_quantization} (W4A16 / FP16 / static FP8 W8A16)."
            )

    @classmethod
    def _validate_a7x0_kv_and_quant(cls, vllm_config: "VllmConfig") -> None:
        cache_config = getattr(vllm_config, "cache_config", None)
        kv_cache_dtype = (
            getattr(cache_config, "cache_dtype", None)
            if cache_config is not None
            else None
        )
        if isinstance(kv_cache_dtype, str):
            kv_low = kv_cache_dtype.strip().lower()
            if kv_low.startswith("fp8"):
                raise ValueError(
                    f"KV cache dtype {kv_cache_dtype!r} is not supported on Intel Arc "
                    "A7X0 (DG2 / Xe-HPG): DG2 lacks native FP8 hardware. Use "
                    "'--kv-cache-dtype auto' or 'float16'."
                )
            if kv_low in ("bfloat16", "bf16"):
                raise ValueError(
                    f"KV cache dtype {kv_cache_dtype!r} is not supported on Intel Arc "
                    "A7X0 (DG2 / Xe-HPG): DG2 has known bfloat16 accuracy/XMX issues. "
                    "Use '--kv-cache-dtype auto' or 'float16'."
                )

        model_config = getattr(vllm_config, "model_config", None)
        quant_method = (
            getattr(model_config, "quantization", None)
            if model_config is not None
            else None
        )
        if quant_method:
            cls.verify_quantization(str(quant_method))

        quant_config = getattr(vllm_config, "quant_config", None)
        hf_cfg = (
            getattr(model_config, "hf_config", None)
            if model_config is not None
            else None
        )
        arch_cfg = (
            getattr(model_config, "model_arch_config", None)
            if model_config is not None
            else None
        )
        raw_qcfg = getattr(hf_cfg, "quantization_config", None) or getattr(
            arch_cfg, "quantization_config", None
        )
        is_moe = bool(getattr(model_config, "is_moe", False))

        qcfg_name = ""
        if quant_config is not None and callable(getattr(quant_config, "get_name", None)):
            qcfg_name = _norm_enum_or_str(quant_config.get_name())
        raw_qmethod = (
            _norm_enum_or_str(raw_qcfg.get("quant_method"))
            if isinstance(raw_qcfg, dict)
            else ""
        )

        # Reject INC MXFP4/MXFP8, INC block-wise FP8, and INC W4A8 on DG2
        if qcfg_name == "inc" or raw_qmethod in ("inc", "auto_round", "auto-round"):
            data_type = _norm_enum_or_str(
                getattr(quant_config, "data_type", None)
                or (raw_qcfg.get("data_type") if isinstance(raw_qcfg, dict) else None)
            )
            packing_format = _norm_enum_or_str(
                getattr(quant_config, "packing_format", None)
                or (
                    raw_qcfg.get("packing_format")
                    if isinstance(raw_qcfg, dict)
                    else None
                )
            )
            if "mx_fp" in data_type or "llm_compressor" in packing_format:
                raise ValueError(
                    "INC MXFP4/MXFP8 quantization is not supported on Intel Arc A7X0 "
                    "(DG2 / Xe-HPG). Use INC INT4 (W4A16) instead."
                )
            if data_type in ("fp", "fp8") or "auto_round:fp8" in packing_format:
                raise ValueError(
                    "INC block-wise FP8 quantization is not supported on Intel Arc A7X0 "
                    "(DG2 / Xe-HPG): DG2 lacks hardware FP8 XMX. Use W4A16 or static FP8 W8A16."
                )

            if os.environ.get("VLLM_XPU_INC_WNA16_BACKEND", "").strip().lower() == "w4a8":
                raise ValueError(
                    "INC W4A8 (`VLLM_XPU_INC_WNA16_BACKEND=w4a8`) is not supported on "
                    "Intel Arc A7X0 (DG2 / Xe-HPG). Use INT4 W4A16 instead."
                )

            weight_bits = getattr(quant_config, "weight_bits", None) or (
                raw_qcfg.get("bits") or raw_qcfg.get("weight_bits")
                if isinstance(raw_qcfg, dict)
                else None
            )
            act_bits = getattr(quant_config, "act_bits", None) or (
                raw_qcfg.get("act_bits") if isinstance(raw_qcfg, dict) else None
            )
            act_dtype = _norm_enum_or_str(
                getattr(quant_config, "act_data_type", None)
                or (
                    raw_qcfg.get("act_data_type")
                    if isinstance(raw_qcfg, dict)
                    else None
                )
            )
            if weight_bits == 4 and (
                act_bits == 8 or act_dtype in ("int", "int8", "fp", "fp8")
            ):
                raise ValueError(
                    "INC W4A8 quantization is not supported on Intel Arc A7X0 "
                    "(DG2 / Xe-HPG). Use INT4 W4A16 instead."
                )
            extra_cfg = getattr(quant_config, "extra_config", None) or (
                raw_qcfg.get("extra_config") if isinstance(raw_qcfg, dict) else None
            )
            if isinstance(extra_cfg, dict):
                for layer_cfg in extra_cfg.values():
                    if not isinstance(layer_cfg, dict):
                        continue
                    lw_bits = layer_cfg.get("bits", weight_bits)
                    la_bits = layer_cfg.get("act_bits")
                    la_dtype = _norm_enum_or_str(layer_cfg.get("act_data_type"))
                    if lw_bits == 4 and (
                        la_bits == 8 or la_dtype in ("int", "int8", "fp", "fp8")
                    ):
                        raise ValueError(
                            "INC W4A8 layer configuration is not supported on Intel "
                            "Arc A7X0 (DG2 / Xe-HPG). Use INT4 W4A16 instead."
                        )

        # Validate compressed-tensors schemes: allow WNA16 & static per-tensor/channel FP8 W8A16;
        # reject MXFP4/NVFP4/MXFP8, W8A8 FP8, W4A8 FP8, Block-FP8, FP8 MoE, and FP8 KV cache.
        if qcfg_name == "compressed-tensors" or raw_qmethod == "compressed-tensors":
            kv_scheme = getattr(quant_config, "kv_cache_scheme", None) or (
                raw_qcfg.get("kv_cache_scheme") if isinstance(raw_qcfg, dict) else None
            )
            if kv_scheme:
                raise ValueError(
                    "compressed-tensors FP8 KV cache is not supported on Intel Arc "
                    "A7X0 (DG2 / Xe-HPG). Use FP16/auto KV cache."
                )
            global_fmt = _norm_enum_or_str(
                getattr(quant_config, "quant_format", None)
                or (raw_qcfg.get("format") if isinstance(raw_qcfg, dict) else None)
            )
            if any(tok in global_fmt for tok in ("mxfp4", "nvfp4", "mxfp8", "w4a4")):
                raise ValueError(
                    f"compressed-tensors format {global_fmt!r} is not supported on "
                    "Intel Arc A7X0 (DG2 / Xe-HPG)."
                )

            schemes: dict[str, Any] = {}
            target_scheme_map = getattr(quant_config, "target_scheme_map", None)
            if isinstance(target_scheme_map, dict):
                schemes.update(target_scheme_map)
            elif isinstance(raw_qcfg, dict) and isinstance(
                raw_qcfg.get("config_groups"), dict
            ):
                for grp_name, grp in raw_qcfg["config_groups"].items():
                    if isinstance(grp, dict):
                        schemes[str(grp_name)] = grp

            for target_name, scheme in schemes.items():
                if not isinstance(scheme, dict):
                    continue
                scheme_fmt = _norm_enum_or_str(scheme.get("format"))
                if any(tok in scheme_fmt for tok in ("mxfp4", "nvfp4", "mxfp8", "w4a4")):
                    raise ValueError(
                        f"compressed-tensors format {scheme_fmt!r} on target "
                        f"{target_name!r} is not supported on Intel Arc A7X0 (DG2)."
                    )
                w_arg = scheme.get("weights")
                a_arg = scheme.get("input_activations")

                def _arg_field(arg: Any, key: str, default: Any = None) -> Any:
                    if arg is None:
                        return default
                    if isinstance(arg, dict):
                        return arg.get(key, default)
                    return getattr(arg, key, default)

                w_type = _norm_enum_or_str(_arg_field(w_arg, "type"))
                w_bits = _arg_field(w_arg, "num_bits")
                w_strat = _norm_enum_or_str(_arg_field(w_arg, "strategy"))
                w_block = _arg_field(w_arg, "block_structure")
                a_type = _norm_enum_or_str(_arg_field(a_arg, "type"))

                if w_type == "float" and w_bits == 4:
                    raise ValueError(
                        "compressed-tensors 4-bit float (FP4/MXFP4) is not supported "
                        "on Intel Arc A7X0 (DG2 / Xe-HPG)."
                    )
                if a_type == "float":
                    raise ValueError(
                        "compressed-tensors floating-point activation quantization "
                        "(W8A8 FP8 / W4A8 FP8 / MXFP) is not supported on Intel Arc "
                        "A7X0 (DG2 / Xe-HPG). Use W4A16 or static FP8 W8A16."
                    )
                if w_type == "float" and w_bits == 8:
                    if w_strat == "block" or w_block is not None:
                        raise ValueError(
                            "compressed-tensors block-wise FP8 is not supported on "
                            "Intel Arc A7X0 (DG2 / Xe-HPG). Use W4A16 or static "
                            "per-tensor/per-channel FP8 W8A16."
                        )
                    t_low = str(target_name).lower()
                    if is_moe and (
                        "linear" in t_low or "moe" in t_low or "expert" in t_low
                    ):
                        raise ValueError(
                            "FP8 MoE quantization is not supported on Intel Arc A7X0 "
                            "(DG2 / Xe-HPG). Use W4A16 MoE instead."
                        )

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype) -> None:
        if dtype == torch.bfloat16:
            device_name = cls.get_device_name(0)
            if is_arc_a7x0_name(device_name) or cls.is_xe_hpg():
                raise ValueError(
                    f"Intel Arc A7X0 ({device_name}) does not support native "
                    "bfloat16 XMX acceleration and has known bfloat16 accuracy "
                    "issues. Use float16 instead (`--dtype=float16` or `--dtype=half`)."
                )

    @classmethod
    def get_optimal_workgroup_config(cls, device_id: int = 0) -> dict[str, int]:
        """Return dynamic workgroup/XVE tiling hints for A770 (32 Xe) vs A750 (28 Xe)."""
        info = classify_a7x0_device(device_id)
        xe_cores = info.xe_cores if info.xe_cores > 0 else A750_XE_CORES
        xves = (
            info.max_compute_units
            if info.max_compute_units > 0
            else xe_cores * XVES_PER_XE_CORE
        )
        return {
            "xe_cores": xe_cores,
            "max_compute_units": xves,
            "recommended_cta_multiple": xe_cores,
            "is_cut_die_a750": int(xe_cores == A750_XE_CORES),
            "is_full_die_a770": int(xe_cores == A770_XE_CORES),
        }

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        install_a7x0_memory_accounting()

        # Disable Xe-HPC/Xe2 HW 2D block I/O tensor descriptors unless user forced them
        if "VLLM_TRITON_USE_TD" not in os.environ:
            os.environ["VLLM_TRITON_USE_TD"] = "0"

        # Disable Xe2-tuned sampler kernel by default on DG2 unless opted in
        if "VLLM_XPU_USE_SAMPLER_KERNEL" not in os.environ:
            os.environ["VLLM_XPU_USE_SAMPLER_KERNEL"] = "0"

        # Keep [N, K] row-major weights for ESIMD FP16 GEMV by default
        if "VLLM_XPU_FORCE_N_CONTIG_WEIGHT" not in os.environ:
            os.environ["VLLM_XPU_FORCE_N_CONTIG_WEIGHT"] = "0"

        model_config = getattr(vllm_config, "model_config", None)
        if model_config is not None:
            hf_cfg = getattr(model_config, "hf_config", None)
            model_type = getattr(hf_cfg, "model_type", None)
            if isinstance(model_type, str) and model_type:
                cls.verify_model_arch(model_type)
            arch = getattr(model_config, "architecture", None)
            if isinstance(arch, str) and arch:
                cls.verify_model_arch(arch)

            # Auto-coerce HF config bfloat16 -> float16 unless user disables auto-coercion
            if getattr(model_config, "dtype", None) == torch.bfloat16:
                if _env_flag("VLLM_A7X0_AUTO_FP16", default="1"):
                    logger.warning_once(
                        "Intel Arc A7X0 (Xe-HPG / DG2) detected with dtype=bfloat16; "
                        "automatically coercing model dtype to torch.float16. "
                        "Set VLLM_A7X0_AUTO_FP16=0 to reject bfloat16 strictly."
                    )
                    model_config.dtype = torch.float16
                else:
                    cls.check_if_supports_dtype(torch.bfloat16)

            # DG2 / Alchemist has no hardware fp64 aspect -> disable fp64 Gumbel noise
            if getattr(model_config, "use_fp64_gumbel", False):
                logger.warning_once(
                    "Intel Arc A7X0 (DG2) lacks hardware fp64 support; "
                    "disabling model_config.use_fp64_gumbel to prevent "
                    "Required aspect fp64 RuntimeError."
                )
                model_config.use_fp64_gumbel = False

        cls._validate_a7x0_kv_and_quant(vllm_config)

        # Force GatedDeltaNet to FLA Triton path instead of Xe2 SYCL-TLA
        additional_config = getattr(vllm_config, "additional_config", None)
        if additional_config is None:
            vllm_config.additional_config = {"gdn_prefill_backend": "triton"}
        elif isinstance(additional_config, dict):
            additional_config.setdefault("gdn_prefill_backend", "triton")

        # Topology diagnostics & heterogeneous A770 + A750 multi-GPU check
        topo_device_ids: list[int] | None = None
        try:
            from vllm.platforms.interface import get_assigned_physical_gpu_ids

            assigned = get_assigned_physical_gpu_ids()
            if assigned:
                n_vis = cls.device_count()
                mapped: list[int] = []
                for logical_idx in range(len(assigned)):
                    try:
                        vis_id = cls.logical_device_id_to_visible_device_id(logical_idx)
                    except Exception:
                        vis_id = assigned[logical_idx]
                    if 0 <= vis_id < n_vis and vis_id not in mapped:
                        mapped.append(vis_id)
                if mapped:
                    topo_device_ids = mapped
        except Exception:
            topo_device_ids = None

        topology = get_a7x0_topology_info(device_ids=topo_device_ids)
        for warn in topology.warnings:
            logger.warning_once("%s", warn)

        from .multi_gpu import (
            compute_heterogeneous_pp_partition,
            configure_oneccl_for_a7x0,
            probe_pcie_rebar_and_driver,
            resolve_model_num_hidden_layers,
        )

        pci_health = probe_pcie_rebar_and_driver()
        for pci_warn in pci_health.warnings:
            logger.warning_once("%s", pci_warn)

        parallel_config = getattr(vllm_config, "parallel_config", None)
        if parallel_config is not None:
            world_size = getattr(parallel_config, "world_size", 1)
            tp_size = getattr(parallel_config, "tensor_parallel_size", 1)
            pp_size = getattr(parallel_config, "pipeline_parallel_size", 1)
            if world_size > 1:
                configure_oneccl_for_a7x0(
                    world_size, pci_health=pci_health, apply_env=True
                )
            if tp_size > 1 and not topology.is_homogeneous:
                logger.warning_once(
                    "Running Tensor Parallelism (TP=%d) across heterogeneous Arc A7X0 "
                    "cards (min VRAM %.1f GiB). Ensure max_model_len and "
                    "gpu_memory_utilization fit within the smallest 8 GiB card, "
                    "or use Pipeline Parallelism (--pipeline-parallel-size).",
                    tp_size,
                    topology.min_memory_bytes / (1024**3),
                )
            if (
                pp_size > 1
                and not topology.is_homogeneous
                and "VLLM_PP_LAYER_PARTITION" not in os.environ
                and len(topology.devices) >= pp_size * tp_size
            ):
                num_layers = resolve_model_num_hidden_layers(model_config)
                if num_layers is not None and num_layers >= pp_size:
                    stage_devs = []
                    for stage_idx in range(pp_size):
                        group = topology.devices[
                            stage_idx * tp_size : (stage_idx + 1) * tp_size
                        ]
                        bottleneck = min(
                            group, key=lambda d: (d.total_memory_bytes, d.xe_cores)
                        )
                        stage_devs.append(bottleneck)
                    partition = compute_heterogeneous_pp_partition(
                        num_layers,
                        stage_devs,
                    )
                    os.environ["VLLM_PP_LAYER_PARTITION"] = partition
                    logger.warning_once(
                        "Heterogeneous Arc A7X0 Pipeline Parallelism (PP=%d, TP=%d) detected; "
                        "auto-setting VLLM_PP_LAYER_PARTITION=%s for %d layers.",
                        pp_size,
                        tp_size,
                        partition,
                        num_layers,
                    )

        cls._apply_i915_long_prefill_guards(vllm_config, pci_health)

        super().check_and_update_config(vllm_config)

        # Optional opt-in to enable ESIMD RMSNorm / SiluAndMul OOT ops under Inductor
        compilation_config = getattr(vllm_config, "compilation_config", None)
        if (
            _env_flag("VLLM_A7X0_ESIMD_CUSTOM_OPS", default="0")
            and compilation_config is not None
        ):
            custom_ops = getattr(compilation_config, "custom_ops", None)
            if isinstance(custom_ops, list):
                for op_name in ("rms_norm", "silu_and_mul"):
                    if f"+{op_name}" not in custom_ops and f"-{op_name}" not in custom_ops:
                        custom_ops.append(f"+{op_name}")

        # XPU Graph guard: DG2 has known corruption/crash issues under static XPU graphs;
        # disable cudagraph_mode by default unless VLLM_A7X0_ENABLE_XPU_GRAPH=1.
        if not cls.support_static_graph_mode() and compilation_config is not None:
            try:
                from vllm.config.compilation import CUDAGraphMode

                none_mode = CUDAGraphMode.NONE
            except Exception:
                none_mode = 0
            if getattr(compilation_config, "cudagraph_mode", none_mode) != none_mode:
                logger.warning_once(
                    "Arc A7X0 (DG2): disabling XPU Graph (cudagraph_mode=NONE) for stability. "
                    "Set VLLM_A7X0_ENABLE_XPU_GRAPH=1 to opt in experimentally."
                )
            compilation_config.cudagraph_mode = none_mode

        if not cls.support_static_graph_mode() and compilation_config is not None:
            try:
                from vllm.config.compilation import CUDAGraphMode

                compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            except Exception:
                compilation_config.cudagraph_mode = 0

    @classmethod
    def _apply_i915_long_prefill_guards(
        cls, vllm_config: "VllmConfig", pci_health: Any
    ) -> None:
        """Guard long-context prefill on Linux i915 against ccs0 fence timeouts (Issue #13).

        On Intel Arc A7X0 running Linux ``i915`` (default ``preempt_timeout_ms=640``,
        ``heartbeat_interval_ms=2500``), overlapping async-scheduled 1024+ token
        prefill steps at 16k–32k context can saturate ``ccs0`` and trigger
        ``Fence expiration time out i915-...:VLLM::EngineCor`` stalls.
        """
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if scheduler_config is None:
            return

        drivers = getattr(pci_health, "drivers", ()) or ()
        is_i915 = "i915" in drivers

        model_config = getattr(vllm_config, "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        if not isinstance(max_model_len, int) or max_model_len <= 0:
            max_model_len = getattr(scheduler_config, "max_model_len", 0) or 0

        # 1) Prevent overlapping async prefill chunks from piling up in the i915 ring.
        if (
            is_i915
            and max_model_len >= 8192
            and not _env_flag("VLLM_A7X0_I915_ALLOW_ASYNC_SCHED", default="0")
        ):
            cur_async = getattr(scheduler_config, "async_scheduling", None)
            if cur_async is not False:
                logger.warning_once(
                    "Arc A7X0 (i915) with max_model_len=%d: disabling async_scheduling "
                    "to prevent overlapping long-prefill submissions from triggering "
                    "i915 DMA fence timeouts. Set VLLM_A7X0_I915_ALLOW_ASYNC_SCHED=1 "
                    "to override.",
                    max_model_len,
                )
                scheduler_config.async_scheduling = False

        # 2) Bound chunked-prefill batch size on i915 when timeouts are short/unverified.
        cap_raw = os.environ.get("VLLM_A7X0_I915_MAX_BATCHED_TOKENS", "auto").strip().lower()
        if cap_raw in ("0", "off", "false", "no", "none", "disable"):
            return

        target_cap: int | None = None
        if cap_raw and cap_raw != "auto":
            try:
                parsed_cap = int(cap_raw)
                if parsed_cap > 0:
                    target_cap = parsed_cap
            except ValueError:
                target_cap = None
        elif is_i915 and max_model_len >= 16384:
            # Only skip the auto cap when every i915 Arc GPU explicitly reports
            # disabled (0) or relaxed (>= 5000 ms) preempt AND heartbeat timeouts.
            i915_devs = [
                d
                for d in (getattr(pci_health, "devices", ()) or ())
                if getattr(d, "kernel_driver", "") == "i915"
            ]
            all_relaxed = bool(i915_devs) and all(
                (
                    getattr(d, "preempt_timeout_ms", None) == 0
                    or (
                        isinstance(getattr(d, "preempt_timeout_ms", None), int)
                        and getattr(d, "preempt_timeout_ms") >= 5000
                    )
                )
                and (
                    getattr(d, "heartbeat_interval_ms", None) == 0
                    or (
                        isinstance(getattr(d, "heartbeat_interval_ms", None), int)
                        and getattr(d, "heartbeat_interval_ms") >= 5000
                    )
                )
                for d in i915_devs
            )
            if not all_relaxed:
                target_cap = 512

        if target_cap is None:
            return

        if not getattr(scheduler_config, "enable_chunked_prefill", False):
            return
        if getattr(scheduler_config, "is_multimodal_model", False):
            return

        cur_batched = getattr(scheduler_config, "max_num_batched_tokens", None)
        max_num_seqs = getattr(scheduler_config, "max_num_seqs", 1) or 1
        effective_cap = max(int(target_cap), int(max_num_seqs))
        if isinstance(cur_batched, int) and cur_batched > effective_cap:
            logger.warning_once(
                "Arc A7X0 (i915) with max_model_len=%d: capping max_num_batched_tokens "
                "from %d to %d to keep single prefill steps within i915 compute "
                "preemption/fence timeout budgets. Set "
                "VLLM_A7X0_I915_MAX_BATCHED_TOKENS=0 to disable this cap.",
                max_model_len,
                cur_batched,
                effective_cap,
            )
            scheduler_config.max_num_batched_tokens = effective_cap
            if getattr(scheduler_config, "max_num_encoder_input_tokens", None) == cur_batched:
                scheduler_config.max_num_encoder_input_tokens = effective_cap
            if getattr(scheduler_config, "encoder_cache_size", None) == cur_batched:
                scheduler_config.encoder_cache_size = effective_cap

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        """Disable XPU static graphs on DG2 unless explicitly opted in."""
        return _env_flag("VLLM_A7X0_ENABLE_XPU_GRAPH", default="0")

    @classmethod
    def get_triton_attn_dg2_config(
        cls,
        head_size_padded: int,
        max_seqlen_q: int,
        is_3d: bool,
        element_size: int = 2,
        is_fp8_kv: bool = False,
    ) -> Any:
        """Return 128-GRF safe Triton unified_attention launch parameters."""
        from .triton_a7x0_config import get_dg2_triton_attn_config

        return get_dg2_triton_attn_config(
            head_size_padded=head_size_padded,
            max_seqlen_q=max_seqlen_q,
            is_3d=is_3d,
            element_size=element_size,
            is_fp8_kv=is_fp8_kv,
        )

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        kv_cache_dtype = attn_selector_config.kv_cache_dtype
        if kv_cache_dtype is not None and kv_cache_dtype.startswith("turboquant_"):
            logger.info_once("Arc A7X0: using TurboQuant attention backend.")
            return AttentionBackendEnum.TURBOQUANT.get_path()

        if attn_selector_config.use_sparse:
            raise ValueError(
                "XPU_MLA_SPARSE relies on Xe2/Xe3 SYCL-TLA kernels and is not "
                "supported on Intel Arc A7X0 (DG2)."
            )

        if attn_selector_config.use_mla:
            if selected_backend == AttentionBackendEnum.FLASH_ATTN_MLA:
                logger.warning_once(
                    "Arc A7X0 (DG2) does not support Xe2 FlashAttnMLA; "
                    "routing to TRITON_MLA."
                )
            return AttentionBackendEnum.TRITON_MLA.get_path()

        if selected_backend == AttentionBackendEnum.TORCH_SDPA:
            return AttentionBackendEnum.TORCH_SDPA.get_path()

        if selected_backend == AttentionBackendEnum.FLASH_ATTN:
            if _env_flag("VLLM_A7X0_STRICT_BACKEND", default="0"):
                raise ValueError(
                    "FLASH_ATTN on XPU requires Xe2/Xe3 SYCL-TLA kernels and is "
                    "unsupported on Intel Arc A7X0 (DG2). Use TRITON_ATTN."
                )
            logger.warning_once(
                "Arc A7X0 (DG2) cannot execute Xe2/Xe3 FlashAttention SYCL-TLA "
                "kernels; overriding FLASH_ATTN -> TRITON_ATTN."
            )

        # Issue #12: verify DG2 64 KiB shared-memory budget before accepting requests.
        head_size = getattr(attn_selector_config, "head_size", None)
        if isinstance(head_size, int) and head_size > 0:
            from .triton_a7x0_config import (
                DG2_MAX_SLM_BYTES,
                validate_dg2_triton_attn_slm,
            )

            q_dtype = getattr(attn_selector_config, "dtype", None)
            elem_size = getattr(q_dtype, "itemsize", None)
            if not isinstance(elem_size, int) or elem_size <= 0:
                q_dtype_str = str(q_dtype).lower()
                elem_size = (
                    4
                    if "32" in q_dtype_str
                    else (1 if "fp8" in q_dtype_str or "float8" in q_dtype_str else 2)
                )
            kv_str = str(kv_cache_dtype or "").lower()
            is_fp8_kv = kv_str.startswith("fp8")
            fits_slm, req_slm, sel_cfg = validate_dg2_triton_attn_slm(
                head_size=head_size,
                element_size=elem_size,
                is_fp8_kv=is_fp8_kv,
            )
            if not fits_slm:
                raise ValueError(
                    f"TRITON_ATTN configuration (head_size={head_size}, dtype={q_dtype}, "
                    f"TILE_SIZE={sel_cfg.tile_size}, num_stages={sel_cfg.num_stages}) "
                    f"requires {req_slm} bytes of shared memory, exceeding Intel Arc "
                    f"A7X0 (DG2) hardware limit ({DG2_MAX_SLM_BYTES} bytes). "
                    "Use '--dtype float16' or '--attention-backend TORCH_SDPA'."
                )

        if _env_flag("VLLM_A7X0_USE_CUSTOM_ATTN", default="0"):
            from .paged_attn_a7x0 import get_a7x0_attention_backend_path

            custom_path = get_a7x0_attention_backend_path()
            if custom_path is not None:
                logger.info_once(
                    "Arc A7X0: using hybrid A7X0AttentionBackend "
                    "(SYCL SIMD16 decode + DG2-tuned TRITON_ATTN prefill)."
                )
                return custom_path
            logger.warning_once(
                "VLLM_A7X0_USE_CUSTOM_ATTN=1 requested but `_a7x0_C.paged_attn_decode` "
                "is unavailable; falling back to TRITON_ATTN."
            )

        logger.info_once(
            "Arc A7X0: using TRITON_ATTN backend (VLLM_TRITON_USE_TD=%s).",
            os.environ.get("VLLM_TRITON_USE_TD", "0"),
        )
        return AttentionBackendEnum.TRITON_ATTN.get_path()

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        return [
            AttentionBackendEnum.TRITON_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
        ]

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        if backend == AttentionBackendEnum.TORCH_SDPA:
            return AttentionBackendEnum.TORCH_SDPA
        if backend == AttentionBackendEnum.FLASH_ATTN:
            logger.warning_once(
                "Arc A7X0 ViT attention: overriding unsupported Xe2 FLASH_ATTN -> TRITON_ATTN."
            )
        return AttentionBackendEnum.TRITON_ATTN
