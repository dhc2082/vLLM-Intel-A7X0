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
- [`device_detect.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/device_detect.py)：准确区分 A770（32 Xe / 512 XVE）与 A750（28 Xe / 448 XVE），支持混卡与核显共存探测。
- [`platform.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/platform.py) & [`plugins.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/plugins.py)：继承上游 `XPUPlatform`，在 `check_and_update_config` 中实现：
  1. 关闭 `VLLM_TRITON_USE_TD=0`、`VLLM_XPU_USE_SAMPLER_KERNEL=0`、`VLLM_XPU_FORCE_N_CONTIG_WEIGHT=0`。
  2. 将 `bfloat16` 自动收敛到硬件友好的 `float16`（受 `VLLM_A7X0_AUTO_FP16` 控制），禁用 `use_fp64_gumbel`。
  3. 强制 `gdn_prefill_backend="triton"` 并注册 `QwenGatedDeltaNetAttentionA7X0`，绕过 DG2 IGC DPAS 崩溃。
  4. 校准 Level Zero + PyTorch `torch.xpu.mem_get_info` 可用显存统计，消除 8GB Arc A750 误报 OOM。
  5. 默认关闭存在乱码风险的静态 XPU Graph（`cudagraph_mode=NONE` / `support_static_graph_mode() -> False`），支持通过 `VLLM_A7X0_ENABLE_XPU_GRAPH=1` 实验性开启。

### 3.2 自研 DG2 SYCL / ESIMD 原生内核（`csrc/a7x0/`）
所有 `.sycl` 算子严格面向 `ACM-G10` 128-GRF 编译，**禁用** `lsc_load_2d`/`lsc_store_2d` 与硬件 `double` (`fp64`) 指令：
- **ESIMD W4A16 解码 GEMV**（[`esimd_gemv_w4a16.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_gemv_w4a16.sycl)）：支持对称与 K-packed 非对称 Zero-Points（由 [`linear_dispatch.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/linear_dispatch.py) 自动重排与缓存），专攻 `M<=4` 访存受限阶段。
- **ESIMD FP16 解码 GEMV**（[`esimd_gemv_fp16.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_gemv_fp16.sycl)）：支持可选融合 Bias，并按 28 vs 32 Xe-Cores 动态切分 `K_SPLIT`。
- **ESIMD Fused Add-RMSNorm / RMSNorm**（[`esimd_rmsnorm_a7x0.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_rmsnorm_a7x0.sycl)）：通过 [`ops_routing.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/ops_routing.py) 注册 `@CustomOp.register_oot(name="rms_norm")`，以 `VL=256/128/64/16` 1D block IO 配合无重叠标量尾部覆盖任意隐藏层维度，将单步 Norm 从 PyTorch 多算子链条收敛为单次微秒级 ESIMD 调用。
- **ESIMD SwiGLU 与 RoPE 解码算子**（[`esimd_act_rope_a7x0.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/esimd_act_rope_a7x0.sycl)）：提供 `esimd_silu_and_mul`（`SiluAndMulA7X0` OOT 覆写）与 `esimd_rotary_embedding`（通过 `RotaryEmbeddingBase` 运行时路由支持 NeoX 与 GPT-J 双风格原地旋转），在 `1 <= M <= 8` 解码阶段消除冗余的 PyTorch 调度税。
- **SYCL SIMD16 Split-K 解码 PagedAttention**（[`sycl_paged_attn_a7x0.sycl`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/csrc/a7x0/sycl_paged_attn_a7x0.sycl)）：基于 `[[sycl::reqd_sub_group_size(16)]]` 与 16 子群 SLM Online-Softmax 归并，零拷贝直读 vLLM XPU 的 strided `NHD` KV Cache，支持 GQA、Softcap、Sliding Window 及非 2 次幂 `head_size`；可通过 `VLLM_A7X0_USE_CUSTOM_ATTN=1` 选择启用，预填充与其他特性自动委托给 128-GRF 调优的 `TRITON_ATTN`。

### 3.3 Triton DG2 128-GRF 调优与补丁队列（`patches/`）
- `patches/vllm-xpu-kernels/0001-dg2-xe-hpg-aot-and-arch-detection.patch`：补充 `acm-g10` / `dg2` AOT 目标与架构探测，并在关闭 XE2/XE3P 时屏蔽 SYCL-TLA。
- `patches/vllm-xpu-kernels/0002-dg2-setup-extension-gating.patch`：令 `setup.py` 与 `CMakeLists.txt` 保持一致的 DG2 构建开关门控（自动跳过 `_vllm_fa2_C` 等 XE2 目标）。
- `patches/vllm/0001-a7x0-triton-td-and-moe-guard.patch`：Triton Tensor Descriptor (`USE_TD`) 与 MoE 对齐门控。
- `patches/vllm/0002-a7x0-memory-allreduce-and-linear.patch`：显存统计校准、XPU `all_reduce_out_place` clone 保护及线性层调度钩子。
- `patches/vllm/0003-a7x0-triton-grf-configs.patch`：结合 [`triton_a7x0_config.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/triton_a7x0_config.py) 对 `triton_unified_attention.py` 施加 `num_stages=1`、`num_warps=2/4` 与按 `head_size` 收窄 `TILE_SIZE` 的 DG2 专用配置。
- `patches/vllm/0004-a7x0-moe-grf-tuning.patch`：结合 [`moe_a7x0_config.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/moe_a7x0_config.py) 对 `fused_moe.py` 注入 `num_stages=1`、`num_warps=4` 及紧凑块尺寸，防止 MoE Triton `OutOfResources`。
- `patches/vllm/0005-a7x0-quant-and-moe-fp8-mxfp-guards.patch`：为 DG2 缺失硬件 FP8/MXFP4/MXFP8 的线性内核与 MoE Oracle 增加防呆回退门控——屏蔽 W8A8 FP8 / MXFP4 / MXFP8 原生硬件矩阵算子（保留 `XPUW8A16FP8LinearKernel` FP8->FP16 反量化路径，并引导 MXFP4/MXFP8 至 Emulation、FP8 MoE 至 Triton），与 [`ops_routing.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/ops_routing.py) 中的运行时兜底协同生效。

---

## 4. 多卡异构并行、容量规划与统一启动器（`multi_gpu.py`、`doctor.py` & `cli.py`）

当检测到 **Arc A770 (16GB) + Arc A750 (8GB)** 混插且开启 Pipeline Parallelism（`--pipeline-parallel-size 2`）时：
1. [`compute_heterogeneous_pp_partition`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/multi_gpu.py) 扣除每卡 ~1.5 GiB 运行时预留后按剩余显存比例计算虚拟层配额，扣除 Stage 0（Embedding）与末级（Norm + LM Head）固定开销，并通过 Hamilton 最大余额法确保每卡至少 1 层且总和严格等于 `num_hidden_layers`（如 32 层模型在 `16G + 8G` 卡上分配为 `23,9` 而非均分 `16,16`），在模型加载前自动写入 `VLLM_PP_LAYER_PARTITION`。
2. [`probe_pcie_rebar_and_driver`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/multi_gpu.py) 读取 Linux sysfs 中的 PCI BAR2 窗口（未开 ReBAR 时常见 256 MiB 报错警示）、链路宽带及 `xe`/`i915` KMD 状态。
3. [`configure_oneccl_for_a7x0`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/multi_gpu.py) 自动确保 `ZE_ENABLE_PCI_ID_ORDERING=1`、`CCL_ATL_TRANSPORT=ofi`，并在消费级无 P2P/ReBAR 主板上切换 `CCL_ZE_IPC_EXCHANGE=sockets`。
4. 统一 CLI [`cli.py`](file:///home/antigravity/dhc2082/vLLM-Intel-A7X0/python/vllm_intel_a7x0/cli.py)（命令 `vllm-a7x0`）内置无需 PyTorch 即可运行的显存/KV 并发估算器（`plan`）与 DG2 安全参数启动包装器（`serve`）。
