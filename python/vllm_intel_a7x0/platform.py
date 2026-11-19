"""vLLM Platform implementation tailored for Intel Arc A770 / A750 (DG2 / Xe-HPG)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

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


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def install_a7x0_memory_accounting() -> None:
    """Ensure torch.accelerator.get_memory_info returns conservative free & native total VRAM.

    On Arc A750 (8 GiB) and A770 (8/16 GiB), Level Zero getMemoryInfo totalSize
    excludes UMD headroom relative to torch.xpu.get_device_properties(dev).total_memory.
    Taking min(l0_free, native_free) and native_total aligns memory profiling.
    """
    orig_get_mem = getattr(torch.accelerator, "get_memory_info", None)
    if getattr(orig_get_mem, "_is_a7x0_wrapped", False):
        return

    def a7x0_get_mem_info(
        device: int | str | torch.device | None = None,
    ) -> tuple[int, int]:
        free, total = (
            orig_get_mem(device)
            if callable(orig_get_mem)
            else torch.xpu.mem_get_info(device)
        )
        if hasattr(torch.xpu, "mem_get_info"):
            dev_idx = (
                torch.xpu.current_device()
                if device is None
                else (
                    device.index
                    if isinstance(device, torch.device) and device.index is not None
                    else int(str(device).split(":")[-1])
                    if isinstance(device, str) and ":" in device
                    else (device if isinstance(device, int) else torch.xpu.current_device())
                )
            )
            native_free, native_total = torch.xpu.mem_get_info(dev_idx)
            if native_total > 0:
                free = min(free, native_free) if free > 0 else native_free
                total = native_total
        return free, total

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

    # Alchemist DG2 supports INT4/W4A16 via oneDNN & Triton, not hardware FP8/FP4
    supported_quantization: list[str] = [
        "awq",
        "gptq",
        "moe_wna16",
        "auto_awq",
        "auto_gptq",
        "inc",
        "compressed-tensors",
    ]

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

        # Force GatedDeltaNet to FLA Triton path instead of Xe2 SYCL-TLA
        additional_config = getattr(vllm_config, "additional_config", None)
        if additional_config is None:
            vllm_config.additional_config = {"gdn_prefill_backend": "triton"}
        elif isinstance(additional_config, dict):
            additional_config.setdefault("gdn_prefill_backend", "triton")

        # Topology diagnostics & heterogeneous A770 + A750 multi-GPU check
        topology = get_a7x0_topology_info()
        for warn in topology.warnings:
            logger.warning_once("%s", warn)

        from .multi_gpu import (
            compute_heterogeneous_pp_partition,
            configure_oneccl_for_a7x0,
            probe_pcie_rebar_and_driver,
            resolve_model_num_hidden_layers,
        )

        parallel_config = getattr(vllm_config, "parallel_config", None)
        if parallel_config is not None:
            world_size = getattr(parallel_config, "world_size", 1)
            tp_size = getattr(parallel_config, "tensor_parallel_size", 1)
            pp_size = getattr(parallel_config, "pipeline_parallel_size", 1)
            if world_size > 1:
                pci_health = probe_pcie_rebar_and_driver()
                for pci_warn in pci_health.warnings:
                    logger.warning_once("%s", pci_warn)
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
                and len(topology.devices) >= pp_size
            ):
                num_layers = resolve_model_num_hidden_layers(model_config)
                if num_layers is not None and num_layers >= pp_size:
                    partition = compute_heterogeneous_pp_partition(
                        num_layers,
                        topology.devices[:pp_size],
                    )
                    os.environ["VLLM_PP_LAYER_PARTITION"] = partition
                    logger.warning_once(
                        "Heterogeneous Arc A7X0 Pipeline Parallelism (PP=%d) detected; "
                        "auto-setting VLLM_PP_LAYER_PARTITION=%s for %d layers.",
                        pp_size,
                        partition,
                        num_layers,
                    )

        # XPU Graph guard: DG2 has known corruption/crash issues under static XPU graphs;
        # disable cudagraph_mode by default unless VLLM_A7X0_ENABLE_XPU_GRAPH=1.
        compilation_config = getattr(vllm_config, "compilation_config", None)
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

        super().check_and_update_config(vllm_config)

        if not cls.support_static_graph_mode() and compilation_config is not None:
            try:
                from vllm.config.compilation import CUDAGraphMode

                compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            except Exception:
                compilation_config.cudagraph_mode = 0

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
