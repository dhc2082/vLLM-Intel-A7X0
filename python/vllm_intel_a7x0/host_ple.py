# SPDX-License-Identifier: Apache-2.0
"""Host-resident Per-Layer Embedding (PLE) support for Intel Arc A7X0 (DG2).

Models such as Google Gemma 4 E4B (``google/gemma-4-E4B-it-qat-w4a16-ct``)
include an unquantized BF16 per-layer embedding table
``embed_tokens_per_layer.weight`` with shape ``[262144, 10752]`` (5.25 GiB).
On 8 GiB Arc A750 / A770-8G cards, allocating this single table on XPU VRAM
immediately fails with ``torch.OutOfMemoryError`` even when decoder CPU offload
is enabled.

Because PLE only performs per-token row lookups during forward (e.g. ~21 KiB
per decode token, ~21 MiB for a 1024-token prefill), keeping the table in
pageable host RAM preserves the official BF16 checkpoint weights while avoiding
any XPU VRAM allocation or ``zeMemAllocHost`` pinned-memory limits.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

from .device_detect import is_arc_a7x0_device

logger = init_logger(__name__)

PLE_PREFIX_TOKEN = "embed_tokens_per_layer"
DEFAULT_AUTO_VRAM_RATIO = 0.40
DEFAULT_LOW_VRAM_THRESHOLD_BYTES = 9 * (1024**3)
DEFAULT_LOW_VRAM_PLE_MIN_BYTES = 2 * (1024**3)

_HOST_PLE_METHOD_CLS_CACHE: dict[type, type] = {}


def is_ple_prefix(prefix: str) -> bool:
    """Return True when a module prefix identifies a per-layer embedding table."""
    if not prefix:
        return False
    return PLE_PREFIX_TOKEN in str(prefix).split(".")


def _dtype_element_size(dtype: Any) -> int:
    elem_sz = getattr(dtype, "itemsize", None)
    if isinstance(elem_sz, int) and elem_sz > 0:
        return elem_sz
    name = str(dtype).lower()
    if "32" in name:
        return 4
    if "64" in name:
        return 8
    if "8" in name:
        return 1
    return 2


def _get_xpu_total_memory_bytes() -> int:
    if not hasattr(torch, "xpu"):
        return 0
    try:
        dev_idx = (
            int(torch.xpu.current_device())
            if hasattr(torch.xpu, "current_device")
            else 0
        )
        props = torch.xpu.get_device_properties(dev_idx)
        return int(getattr(props, "total_memory", 0))
    except Exception:
        return 0


def _is_dg2_active() -> bool:
    try:
        from vllm.platforms import current_platform

        if getattr(current_platform, "is_xe_hpg", lambda: False)():
            return True
    except Exception:
        pass
    if hasattr(torch, "xpu"):
        try:
            dev_idx = (
                int(torch.xpu.current_device())
                if hasattr(torch.xpu, "current_device")
                else 0
            )
            return is_arc_a7x0_device(dev_idx)
        except Exception:
            return False
    return False


def should_use_host_ple(
    prefix: str,
    shard_bytes: int,
    total_vram_bytes: int | None = None,
    *,
    is_dg2: bool | None = None,
) -> bool:
    """Decide whether an unquantized per-layer embedding should reside in host RAM.

    Controlled via ``VLLM_A7X0_CPU_PLE``:
    - ``1`` / ``true`` / ``yes`` / ``on``: always keep unquantized PLE on CPU.
    - ``0`` / ``false`` / ``no`` / ``off``: never offload PLE to CPU.
    - ``auto`` (default): enable automatically on Arc A7X0 / DG2 when the PLE
      shard exceeds 40% of single-GPU VRAM or >= 2 GiB on <= 9 GiB GPUs (e.g.
      5.25 GiB Gemma 4 E4B PLE on 8 GiB Arc A750).
    """
    if not is_ple_prefix(prefix):
        return False

    mode = os.environ.get("VLLM_A7X0_CPU_PLE", "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False

    if is_dg2 is None:
        is_dg2 = _is_dg2_active()
    if not is_dg2:
        return False

    if total_vram_bytes is None:
        total_vram_bytes = _get_xpu_total_memory_bytes()
    if total_vram_bytes <= 0:
        return shard_bytes >= 3 * (1024**3)
    if shard_bytes > int(total_vram_bytes * DEFAULT_AUTO_VRAM_RATIO):
        return True
    if (
        total_vram_bytes <= DEFAULT_LOW_VRAM_THRESHOLD_BYTES
        and shard_bytes >= DEFAULT_LOW_VRAM_PLE_MIN_BYTES
    ):
        return True
    return False


def _config_declares_bfloat16(cfg: Any) -> bool:
    if cfg is None:
        return False
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is None:
            continue
        for attr in ("dtype", "torch_dtype"):
            val = getattr(obj, attr, None)
            if val is None:
                continue
            if val == getattr(torch, "bfloat16", None):
                return True
            norm = str(val).strip().lower()
            if norm in ("bfloat16", "bf16", "torch.bfloat16"):
                return True
    return False


def resolve_host_ple_storage_dtype(
    params_dtype: Any, hf_config: Any = None
) -> Any:
    """Choose host RAM storage dtype for PLE weights.

    Preserves official BF16 weights on CPU when ``VLLM_A7X0_CPU_PLE_DTYPE`` is
    ``auto`` and the checkpoint config declares ``bfloat16`` (even while the
    runtime compute dtype is ``float16`` on DG2).
    """
    override = os.environ.get("VLLM_A7X0_CPU_PLE_DTYPE", "auto").strip().lower()
    if override in ("bf16", "bfloat16"):
        return torch.bfloat16
    if override in ("fp16", "float16", "half"):
        return torch.float16
    if override in ("fp32", "float32", "float"):
        return torch.float32

    if hf_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_cfg = get_current_vllm_config()
            model_cfg = getattr(vllm_cfg, "model_config", None)
            hf_config = getattr(model_cfg, "hf_config", None)
        except Exception:
            hf_config = None

    if _config_declares_bfloat16(hf_config):
        return torch.bfloat16
    return params_dtype


def _compiler_disable(fn):
    compiler_mod = getattr(torch, "compiler", None)
    disable_fn = getattr(compiler_mod, "disable", None)
    if callable(disable_fn):
        return disable_fn(fn)
    return fn


@_compiler_disable
def _host_embedding_lookup(
    input_: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: Any,
) -> torch.Tensor:
    """Gather embedding rows from CPU weight and move tiny output to caller device."""
    target_device = getattr(input_, "device", None)
    dev_type = getattr(target_device, "type", str(target_device or "cpu"))
    on_cpu = target_device is None or str(dev_type).startswith("cpu")

    if on_cpu:
        input_cpu = input_.long() if hasattr(input_, "long") else input_
    else:
        input_cpu = input_.to(device="cpu", non_blocking=False)
        if hasattr(input_cpu, "long"):
            input_cpu = input_cpu.long()

    out_cpu = F.embedding(input_cpu, weight)
    if out_dtype is not None and getattr(out_cpu, "dtype", None) != out_dtype:
        out_cpu = out_cpu.to(dtype=out_dtype)

    if not on_cpu:
        return out_cpu.to(device=target_device, non_blocking=False)
    return out_cpu


def get_host_resident_embedding_method_cls(base_cls: type) -> type:
    """Return a HostResidentEmbeddingMethod subclass of UnquantizedEmbeddingMethod."""
    cached = _HOST_PLE_METHOD_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    class HostResidentEmbeddingMethod(base_cls):  # type: ignore[valid-type,misc]
        """Unquantized embedding method whose weight tensor stays in host RAM."""

        requires_device_loading: bool = False
        supports_pre_processed_weights: bool = True
        _is_a7x0_host_ple_method: bool = True

        def __init__(self, storage_dtype: Any = None) -> None:
            super().__init__()
            self.storage_dtype = storage_dtype

        def create_weights(
            self,
            layer: Any,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: Any,
            **extra_weight_attrs: Any,
        ) -> None:
            del input_size, output_size
            from vllm.model_executor.utils import set_weight_attrs

            rows = sum(output_partition_sizes)
            cols = input_size_per_partition
            weight_dtype = (
                self.storage_dtype
                if self.storage_dtype is not None
                else resolve_host_ple_storage_dtype(params_dtype)
            )
            raw_tensor = torch.empty(
                rows,
                cols,
                dtype=weight_dtype,
                device="cpu",
            )
            param_cls = getattr(getattr(torch, "nn", None), "Parameter", None)
            weight = (
                param_cls(raw_tensor, requires_grad=False)
                if callable(param_cls)
                else raw_tensor
            )
            set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
            layer.register_parameter("weight", weight)
            set_weight_attrs(weight, extra_weight_attrs)

            nbytes = rows * cols * _dtype_element_size(weight_dtype)
            logger.info_once(
                "Arc A7X0: keeping %s resident in host RAM (%s, shape=[%d, %d], "
                "%.2f GiB) to avoid XPU OOM.",
                getattr(layer, "prefix", PLE_PREFIX_TOKEN) or PLE_PREFIX_TOKEN,
                weight_dtype,
                rows,
                cols,
                nbytes / (1024**3),
            )

        def process_weights_after_loading(self, layer: Any) -> None:
            del layer
            return None

        def embedding(self, layer: Any, input_: torch.Tensor) -> torch.Tensor:
            out_dtype = getattr(layer, "params_dtype", None) or getattr(
                layer.weight, "dtype", None
            )
            return _host_embedding_lookup(input_, layer.weight, out_dtype)

    _HOST_PLE_METHOD_CLS_CACHE[base_cls] = HostResidentEmbeddingMethod
    return HostResidentEmbeddingMethod


def build_host_resident_embedding_method(
    params_dtype: Any = None,
    *,
    storage_dtype: Any = None,
    hf_config: Any = None,
) -> Any:
    """Instantiate HostResidentEmbeddingMethod backed by vLLM's UnquantizedEmbeddingMethod."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    cls = get_host_resident_embedding_method_cls(UnquantizedEmbeddingMethod)
    eff_storage = (
        storage_dtype
        if storage_dtype is not None
        else resolve_host_ple_storage_dtype(params_dtype, hf_config=hf_config)
    )
    return cls(storage_dtype=eff_storage)


def install_host_ple_hook() -> bool:
    """Idempotently wrap VocabParallelEmbedding.__init__ for host-resident PLE.

    Works both on patched vLLM and on stock upstream ``vllm 0.34.0+xpu`` when
    the ``vllm-intel-a7x0`` OOT plugin is installed.
    """
    try:
        import vllm.model_executor.layers.vocab_parallel_embedding as vpe_mod
    except Exception as exc:  # pragma: no cover
        logger.debug("Skipping host PLE hook: %s", exc)
        return False

    vpe_cls = getattr(vpe_mod, "VocabParallelEmbedding", None)
    lm_head_cls = getattr(vpe_mod, "ParallelLMHead", None)
    unquant_cls = getattr(vpe_mod, "UnquantizedEmbeddingMethod", None)
    if vpe_cls is None or unquant_cls is None:
        return False

    orig_init = getattr(vpe_cls, "__init__", None)
    if orig_init is None or getattr(orig_init, "_is_a7x0_host_ple_wrapped", False):
        return True

    def _a7x0_vpe_init(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: Any = None,
        org_num_embeddings: int | None = None,
        padding_size: int = 64,
        quant_config: Any = None,
        prefix: str = "",
        *,
        disable_tp: bool = False,
        reduce_results: bool = True,
        quant_method: Any = None,
        parallel_group: Any = None,
    ):
        is_lm_head = lm_head_cls is not None and isinstance(self, lm_head_cls)
        if not is_lm_head and quant_method is None and is_ple_prefix(prefix):
            resolved = None
            if quant_config is not None:
                nn_mod_cls = getattr(getattr(torch, "nn", None), "Module", None)
                if (
                    isinstance(nn_mod_cls, type)
                    and isinstance(self, nn_mod_cls)
                    and "_modules" not in getattr(self, "__dict__", {})
                ):
                    try:
                        nn_mod_cls.__init__(self)
                    except Exception:
                        pass
                resolve_fn = getattr(vpe_mod, "resolve_quant_method", None)
                if callable(resolve_fn):
                    try:
                        resolved = resolve_fn(quant_config, self, prefix=prefix)
                    except Exception:
                        resolved = None
            if resolved is None or isinstance(resolved, unquant_cls):
                tp_size = 1
                if not disable_tp:
                    if parallel_group is not None:
                        tp_size = int(getattr(parallel_group, "world_size", 1))
                    else:
                        get_tp = getattr(
                            vpe_mod, "get_tensor_model_parallel_world_size", None
                        )
                        if callable(get_tp):
                            try:
                                tp_size = max(1, int(get_tp()))
                            except Exception:
                                tp_size = 1
                pad_fn = getattr(vpe_mod, "pad_vocab_size", None)
                padded_vocab = (
                    int(pad_fn(num_embeddings, padding_size))
                    if callable(pad_fn)
                    else int(num_embeddings)
                )
                rows_per_part = max(1, padded_vocab // max(1, tp_size))
                eff_dtype = (
                    params_dtype
                    if params_dtype is not None
                    else (
                        torch.get_default_dtype()
                        if hasattr(torch, "get_default_dtype")
                        else getattr(torch, "float16", None)
                    )
                )
                storage_dtype = resolve_host_ple_storage_dtype(eff_dtype)
                shard_bytes = (
                    rows_per_part
                    * int(embedding_dim)
                    * _dtype_element_size(storage_dtype)
                )
                if should_use_host_ple(prefix=prefix, shard_bytes=shard_bytes):
                    quant_method = build_host_resident_embedding_method(
                        eff_dtype, storage_dtype=storage_dtype
                    )

        return orig_init(
            self,
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            org_num_embeddings=org_num_embeddings,
            padding_size=padding_size,
            quant_config=quant_config,
            prefix=prefix,
            disable_tp=disable_tp,
            reduce_results=reduce_results,
            quant_method=quant_method,
            parallel_group=parallel_group,
        )

    _a7x0_vpe_init._is_a7x0_host_ple_wrapped = True  # type: ignore[attr-defined]
    vpe_cls.__init__ = _a7x0_vpe_init  # type: ignore[method-assign]
    return True
