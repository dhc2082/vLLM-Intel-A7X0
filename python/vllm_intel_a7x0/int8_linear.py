# SPDX-License-Identifier: Apache-2.0
"""Channelwise INT8 weights and dynamic, symmetric INT8 activations on DG2."""

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear import _POSSIBLE_INT8_KERNELS
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.platforms import PlatformEnum


class DG2Int8LinearKernel(TritonInt8ScaledMMLinearKernel):
    @classmethod
    def is_supported(cls, compute_capability=None):
        if hasattr(torch.ops._a7x0_C, "xmx_w8a8_dynamic") and torch.ops._a7x0_C.is_dg2_arch():
            return True, None
        return False, "requires the native DG2 INT8 XMX kernel"

    @classmethod
    def can_implement(cls, config):
        if config.is_channelwise and config.input_symmetric and not config.is_static_input_scheme:
            return True, None
        return False, "requires channelwise weights and symmetric per-token activations"

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        weight, *_ = self._get_layer_params(layer)
        k, n = weight.shape
        if k % 32 or n % 8 or k > 131071 or not k or not n:
            return
        packed = weight.T.reshape(n // 8, 8, k // 4, 4).transpose(1, 2).contiguous()
        replace_parameter(layer, self.layer_param_names[0], packed)

    def apply_weights(self, layer, x, bias=None):
        weight, scales, *_ = self._get_layer_params(layer)
        if weight.ndim == 2:
            return super().apply_weights(layer, x, bias)
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        dtype = x.dtype if x.dtype == torch.float16 else torch.float32
        if bias is not None:
            if bias.dtype != dtype:
                dtype = torch.float32
            bias = bias.to(dtype).contiguous()
        if rows.dtype in (torch.float16, torch.float32):
            result = torch.ops._a7x0_C.xmx_w8a8_dynamic(rows, weight, scales, bias, dtype)
        else:
            q, activation_scales, _ = ops.scaled_int8_quant(rows, symmetric=True)
            result = torch.ops._a7x0_C.xmx_w8a8(q, weight, activation_scales, scales, bias, dtype)
        return result.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0] * 8)


def register_dg2_int8_kernel():
    kernels = _POSSIBLE_INT8_KERNELS[PlatformEnum.XPU]
    if DG2Int8LinearKernel not in kernels:
        kernels.insert(0, DG2Int8LinearKernel)
