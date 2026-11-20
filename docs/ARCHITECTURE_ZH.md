# vLLM-Intel-A7X0 架构设计与实现原理详解

本文档详细阐述面向 **Intel® Arc™ A770 / Arc A750（Alchemist `ACM-G10` / `DG2` / `Xe-HPG`）** 独立显卡的 vLLM 三层混合推理加速器架构。

---

## 1. 硬件架构基线（Arc A770 vs Arc A750）

两张 GPU 均基于 Intel `ACM-G10` (`DG2` / `Xe-HPG`) 芯片，但存在关键规模与显存差异：

| 架构参数 | Intel Arc A770 (16GB / 8GB) | Intel Arc A750 (8GB) | 适配策略影响 |
|---|---|---|---|
| **PCI Device ID** | `0x56a0` | `0x56a1` | sysfs PCI ID 与 KMD（`xe`/`i915`）识别 |
| **Xe-Cores（计算核）** | **32** | **28**（削减 1/8） | A750 非 2 的幂次核心数；内核需依 `max_compute_units` 动态划分 workgroup/split-K |
| **XVE / XMX 向量/矩阵单元** | **512 XVE / 512 XMX** | **448 XVE / 448 XMX** | XMX DPAS 原生支持 FP16/BF16 计算，不支持 HW FP8 XMX |
| **GRF 寄存器文件** | **128 GRF / HW 线程** | **128 GRF / HW 线程** | Triton 内核需 `num_stages=1` 与受控 `num_warps` 防止本地显存 Spill |
| **Hardware Aspects 缺失** | 无 HW FP64 / 无 2D Block IO / 无 FP8 XMX | 同左 | 强制屏蔽 `VLLM_TRITON_USE_TD`、`use_fp64_gumbel`、Xe2 FlashAttn |
| **GDDR6 显存 & 带宽** | 16 GB（主流）/ ~560 GB/s | 8 GB / ~512 GB/s | A770+A750 混插必须用异构 PP 分层避免 8GB 木桶效应 / OOM |

---

## 2. 三层混合加速架构

```mermaid
flowchart TD
    VLLM["vLLM Engine V1 / Worker (third_party/vllm v0.34.0)"]
    OOT["OOT 插件层 python/vllm_intel_a7x0"]
    KERNELS["原生 DG2 算子层 csrc/a7x0 (_a7x0_C)"]
    PATCHES["最小化上游补丁 patches/"]
    ONEDNN["oneDNN (v3.14.2) W4A16/FP16 GEMM (Prefill)"]
    TRITON["128-GRF 调优 Triton Unified Attention / FLA Triton GDN"]

    VLLM --> OOT
    OOT --> |"Platform 识别 + 精度收敛 (fp16) + XPU Graph Guard"| VLLM
    OOT --> |"混合 PP VLLM_PP_LAYER_PARTITION + oneCCL 韧性配置"| VLLM
    OOT --> |"Decode M<=4 GEMV / M<=8 RMSNorm / opt-in Decode Attn"| KERNELS
    OOT --> |"Prefill / 复杂特性回退"| ONEDNN
    OOT --> |"Attention & Linear Attention 回退"| TRITON
    PATCHES --> |"纯 DG2 AOT (acm-g10) + TD/MoE/内存/AllReduce/Triton GRF"| VLLM
```

---

## 3. 核心模块与算子设计

### 3.1 OOT 插件路由（`python/vllm_intel_a7x0/`）
- [`device_detect.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/device_detect.py)：准确区分 A770（32 Xe / 512 XVE）与 A750（28 Xe / 448 XVE），同时支持运行时按 XVE 或 Xe-Core (`28`/`32`) 归约；当与 `NON_A7X0` 核显共存时自动过滤核显并提示设置 `ZE_AFFINITY_MASK`。
- [`platform.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/platform.py) & [`plugins.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/plugins.py)：继承上游 `XPUPlatform`，在 `plugins.py` 预设 `ZE_ENABLE_PCI_ID_ORDERING=1`，并在 `ArcA7X0Platform` 实现：
  1. 关闭 `VLLM_TRITON_USE_TD=0`、`VLLM_XPU_USE_SAMPLER_KERNEL=0`、`VLLM_XPU_FORCE_N_CONTIG_WEIGHT=0`；声明 `supported_dtypes = [torch.float16, torch.float32]` 与全部 `VLLM_A7X0_*` / oneCCL / `ZE_*` 环境变量。
  2. 将 `bfloat16` 自动收敛到硬件友好的 `float16`（受 `VLLM_A7X0_AUTO_FP16` 控制，并对 `gemma2`/`gemma3`/`glm4` 通过 `verify_model_arch` 输出告警），禁用 `use_fp64_gumbel`。
  3. **量化与 KV Cache Fail-Fast 校验**：保留 `FP16`、`W4A16`（`awq`/`gptq`/`moe_wna16`/`compressed-tensors` WNA16/`inc` INT4）与静态 per-tensor/channel `FP8 W8A16`；直接以 `ValueError` 拒绝 `mxfp4`/`mxfp8`/W8A8 FP8/Block-FP8/FP8 MoE/INC W4A8 与 `fp8*`/`bfloat16` KV Cache。
  4. 强制 `gdn_prefill_backend="triton"` 并注册 `QwenGatedDeltaNetAttentionA7X0`（OOT 键 `"QwenGatedDeltaNetAttention"`）。
  5. 校准 Level Zero + PyTorch `torch.accelerator.get_memory_info` / `torch.xpu.mem_get_info` 可用显存统计，并在 `i915` 驱动上报虚高空闲显存时按 `memory_reserved`/`memory_allocated` 钳位真实剩余显存，消除 8GB Arc A750 误报 OOM 与 KV Cache 过量预估（Issue #10）。
  6. 默认维持 Inductor 上游编译配置（可选 `VLLM_A7X0_ESIMD_CUSTOM_OPS=1` 追加 `+rms_norm` / `+silu_and_mul`），默认关闭静态 XPU Graph（`cudagraph_mode=NONE` / `support_static_graph_mode() -> False`，设 `VLLM_A7X0_ENABLE_XPU_GRAPH=1` 可实验开启）。

### 3.2 自研 DG2 SYCL / ESIMD 原生内核（`csrc/a7x0/`）
所有 `.sycl` 算子严格面向 `ACM-G10` 128-GRF 编译，禁用 `lsc_load_2d`/`lsc_store_2d`、`-ffast-math` 与硬件 `double` (`fp64`) 指令，并在 C++ 入口统一加装 `DeviceGuard` 与 `Meta` Kernel：
- **ESIMD W4A16 解码 GEMV**（[`esimd_gemv_w4a16.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_gemv_w4a16.sycl)）：支持对称与 K-packed 非对称 Zero-Points（由 [`linear_dispatch.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/linear_dispatch.py) 经 `XPUwNa16LinearKernel.process_weights_after_loading` 自动预重排与缓存，并规避 `FakeTensor`），专攻 `M<=4` 访存受限阶段。
- **ESIMD FP16 解码 GEMV**（[`esimd_gemv_fp16.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_gemv_fp16.sycl)）：支持可选融合 Bias，并按 28 vs 32 Xe-Cores 动态切分 `K_SPLIT`（适配 128-GRF SLIM/KS）。
- **ESIMD Fused Add-RMSNorm / RMSNorm**（[`esimd_rmsnorm_a7x0.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_rmsnorm_a7x0.sycl)）：通过 [`ops_routing.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/ops_routing.py) 以 OOT 键 `"RMSNorm"`（保留 `.name = "rms_norm"`）注册 `@CustomOp.register_oot`，以 `VL=128/64/16` 1D block IO 配合无重叠标量尾部覆盖任意隐藏层维度，绕过对齐/非 contiguous/Batch Invariant 场景直接委托上游路径。
- **ESIMD SwiGLU 与 RoPE 解码算子**（[`esimd_act_rope_a7x0.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_act_rope_a7x0.sycl)）：提供 `esimd_silu_and_mul`（OOT 键 `"SiluAndMul"`，保留 `.name = "silu_and_mul"`）与 `esimd_rotary_embedding`（通过 `RotaryEmbedding.forward_xpu` 运行时路由支持 NeoX 与 GPT-J 双风格原地旋转，含 stride/对齐/16 倍数校验），在 `1 <= M <= 8` 解码阶段消除调度开销。
- **SYCL SIMD16 Split-K 解码 PagedAttention**（[`sycl_paged_attn_a7x0.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/sycl_paged_attn_a7x0.sycl)）：基于 `[[sycl::reqd_sub_group_size(16)]]` 与 16 子群 SLM Online-Softmax 归并，零拷贝直读 vLLM XPU 的 strided `NHD` KV Cache；`A7X0AttentionBackend.get_name()` 保持 `"TRITON_ATTN"` 并在 `A7X0AttentionImpl.forward` 校验 `head_size_v == head_size` 与 `kv_cache.shape[-1] == 2 * head_size` 后派发，可通过 `VLLM_A7X0_USE_CUSTOM_ATTN=1` 选择启用。

### 3.3 Triton DG2 128-GRF 调优与补丁队列（`patches/`）
- `patches/vllm-xpu-kernels/0001-dg2-xe-hpg-aot-and-arch-detection.patch`：补充 `acm-g10` / `dg2` AOT 目标与架构探测，并在关闭 XE2/XE3P 时屏蔽 SYCL-TLA。
- `patches/vllm-xpu-kernels/0002-dg2-setup-extension-gating.patch`：令 `setup.py` 与 `CMakeLists.txt` 保持一致的 DG2 构建开关门控（自动跳过 `_vllm_fa2_C` 等 XE2 目标）。
- `patches/vllm-xpu-kernels/0003-offline-vendored-onednn-source-override.patch`：在 `setup.py` 将 `FETCHCONTENT_SOURCE_DIR_*` / `VLLM_CUTLASS_SRC_DIR` / `CMAKE_ARGS` 作为 `-D` CMake Cache 参数透传，并在 `FindoneDNN.cmake` 将 `$ENV{FETCHCONTENT_SOURCE_DIR_ONEDNN}` 写入 CMake Cache 强制使用仓库内置 `third_party/oneDNN` 离线源码。
- `patches/vllm-xpu-kernels/0004-dg2-grouped-gemm-utils-include.patch`：将 `grouped_gemm_interface.cpp`、`moe_shared_fused_interface.cpp` 与 `attn_interface.cpp` 的 `#include "csrc/utils.h"` 统一改为 `#include "utils.h"`，复用目标已配置好的 `csrc` include 目录，消除关闭 `XE2`/`XE3P`/`SYCL_TLA` 时 `_xpu_C` 编译找不到头文件的报错（Issue #5）。
- `patches/vllm-xpu-kernels/0005-dg2-no-fp64-moe-and-sampler-gate.patch`：在 MoE 内核（`MoeTopK`、`TopKGating`、`grouped_topk_fused_kernel_impl`、`TopkGatingSoftplusSqrtKernel`）提交设备内核前将 `routed_scaling_factor` 缩窄为 `float`（保持宿主 API 与 `moe_ops.h` 不变），并在未启用 `XE2`/`XE3P` 时编译期门控 `topk_topp_sampler_kernels.hpp`（配合 `VLLM_XPU_USE_SAMPLER_KERNEL=0` 走回退路径），消除 DG2 `acm-g10` AOT 链接设备端 FP64 报错（Issue #6）。
- `patches/vllm/0001-a7x0-triton-td-and-moe-guard.patch`：`tensor_descriptor.py` 与 `supports_triton_2d_block_io` 门控、MoE 对齐门控以及 `TritonAttentionBackend.validate_configuration` 的 DG2 64 KiB SLM 启动前校验（Issue #12）。
- `patches/vllm/0002-a7x0-memory-allreduce-and-linear.patch`：显存统计校准（含 `i915` `memory_reserved`/`memory_allocated` 钳位）、作用域限定 `is_xe_hpg()` 的 `all_reduce_out_place` clone 保护、`torch_utils.supports_xpu_graph` 及 `mixed_precision/xpu.py` `prepare_w4a16_esimd_cache` 钩子。
- `patches/vllm/0003-a7x0-triton-grf-configs.patch`：结合 [`triton_a7x0_config.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/triton_a7x0_config.py) 对 `triton_unified_attention.py` 施加 `num_stages=1`、`num_warps=2/4` 与按 `head_size`（含 256/512-head FP16 `TILE_SIZE=16` -> 48 KiB ≤ 64 KiB）收窄及硬件级 DG2 探测兜底，消除 Gemma 4 `OutOfResources: shared memory 81920 > 65536`（Issue #12）；同时对长上下文因果 2D Prefill（如 32k Gemma 4 512-head 全局注意力）按工作量预算执行查询子分块与 `torch.xpu.synchronize()` 队列排空（`VLLM_A7X0_TRITON_PREFILL_CHUNK_Q` / `VLLM_A7X0_PREFILL_SYNC_PER_CHUNK`，并在 `ops_routing.py` 为未打补丁的 stock vLLM 提供同等运行时包装），避免长时间独占 DG2 `ccs0` 触发 Linux `i915` `Fence expiration time out`（Issue #13）。
- `patches/vllm/0004-a7x0-moe-grf-tuning.patch`：结合 [`moe_a7x0_config.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/moe_a7x0_config.py) 对 `fused_moe.py` 注入 `num_stages=1`、`num_warps=4` 及紧凑块尺寸，防止 MoE Triton `OutOfResources`。
- `patches/vllm/0005-a7x0-quant-and-moe-fp8-mxfp-guards.patch`：屏蔽 `W8A8 FP8`、`Block-FP8`（含 `TritonFp8BlockScaledMMKernel`）、`MXFP4` / `MXFP8`（含 `_get_priority_backends_for_gpt_oss` 与 `inc_mxfp4_moe.py`）硬件路径并保留 `XPUW8A16FP8LinearKernel`；同时为 `supports_kv_cache_dtype` 与 `triton_reshape_and_cache_flash.py` 添加 DG2 KV Cache 门控，与 [`ops_routing.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/ops_routing.py) 中的运行时兜底协同生效。
- `patches/vllm/0006-a7x0-host-resident-ple.patch`：结合 [`host_ple.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/host_ple.py) 为超大未量化逐层词表（如官方 Gemma 4 E4B 的 5.25 GiB BF16 `embed_tokens_per_layer`）提供主机内存驻留路径（`VLLM_A7X0_CPU_PLE=auto|1|0`、`requires_device_loading=False`），在 8 GiB Arc A750 上自动规避单块 5.25 GiB XPU 显存 OOM 同时保留官方 BF16 权重（Issue #11）。

---

## 4. 多卡异构并行、容量规划与统一启动器（`multi_gpu.py`、`doctor.py` & `cli.py`）

当检测到 **Arc A770 (16GB) + Arc A750 (8GB)** 混插（含 `TP * PP` 混合阶段与核显共存过滤）且开启 Pipeline Parallelism（`--pipeline-parallel-size >= 2`）时：
1. [`compute_heterogeneous_pp_partition`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/multi_gpu.py) 支持按每个 PP Stage 内部 TP 组瓶颈显存计算加权分配：扣除 ~1.5 GiB 运行时预留后按比例分配虚拟层配额，扣除 Stage 0（Embedding）与末级（Norm + LM Head）固定开销，并通过 Hamilton 最大余额法保证总和严格等于 `get_total_num_hidden_layers()`（同质 `pp_size > 2` 时余数层优先分配给中间 Stage 避开首尾开销，如 32 层 `16G + 8G` 分配为 `23,9`），并在模型加载前自动写入 `VLLM_PP_LAYER_PARTITION`。
2. [`probe_pcie_rebar_and_driver`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/multi_gpu.py) 按 `ZE_AFFINITY_MASK`（设备序或 PCI BDF）过滤检查目标设备，以 `IORESOURCE_PREFETCH`（`0x2000`）精确识别 sysfs VRAM BAR2 窗口（未开 ReBAR 时常见 256 MiB 告警）、链路宽带、`xe`/`i915` KMD 状态以及 `i915` `ccs*` 的 `preempt_timeout_ms` / `heartbeat_interval_ms`；`ArcA7X0Platform._apply_i915_long_prefill_guards` 据此在 `i915` 长上下文场景下自动关闭重叠 `async_scheduling` 并按需将非多模态 `max_num_batched_tokens` 钳位至 `512`（Issue #13）。
3. [`configure_oneccl_for_a7x0`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/multi_gpu.py) 自动注入 `ZE_ENABLE_PCI_ID_ORDERING=1`、`CCL_ATL_TRANSPORT=ofi`、`CCL_ZE_ENABLE=1`，并在消费级无 P2P/ReBAR 主板上切换 `CCL_ZE_IPC_EXCHANGE=sockets`。
4. 统一 CLI [`cli.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/cli.py)（命令 `vllm-a7x0`）内置正数校验、含 Embedding/LM-Head 预留与 MQA 微调的纯 Python 显存规划器（`plan`，无 GPU 且未指定 `--sku` 时向 stderr 输出离线回退警示）及支持前置透传参数与覆盖去重的 `vllm serve` 包装器（`serve`，未传 `--layers` 时交由运行时探测真实层数）。
