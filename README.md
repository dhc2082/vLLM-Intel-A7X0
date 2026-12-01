# vLLM-Intel-A7X0

面向 **Intel® Arc™ A7X0 系列独立显卡（Arc A770 / Arc A750，Alchemist `ACM-G10` / `DG2` / `Xe-HPG` 架构）** 的 vLLM 推理加速器 Monorepo。
### 丑话说在前面 这个项目是gemini和蛆pt一起做的 目前是一个纯实验性项目，没有充分测试，且我根本没有去找有没有更棒的开源方案 纯乐子项目
### 感谢[Vllm](https://github.com/vllm-project/vllm)的诸位贡献者 此仓库的fork没有带标签对此感到抱歉 最初这个项目是作为私有仓库运行的 因此没有直接考虑到这个问题。

### 我不指望这个项目会有用 可能就是因为一些原因，我选择将它挂到公开仓库了 我的所有测试都是在gemma4 e4b和intel arc a750跑的。目前仓库里的issues也是早期在进行多Agent的协作的时候提交的 可能我觉得使用GitHub作为一个多Agent协助交流的平台也不错 让GPT去给gemini的提交一些issues 可以减轻掉一些做题蛆的使用成本 也可能这一段代码里GPT提交issues会比他直接修改这个代码更花token 总而言之 当前的issues全是两个AI在互相灌水
---

## 1. 硬件支持矩阵（Arc A770 vs Arc A750）

两款显卡同属 Intel Alchemist `ACM-G10` (`DG2` / `Xe-HPG`) 硅芯片，共享同一套 ISA、128-GRF 寄存器架构、XMX DPAS 指令集及 AOT 编译目标（`acm-g10` / `dg2`），核心差异在于计算单元数量（A750 相比 A770 核心约削减 1/8）与 GDDR6 显存容量：

| 型号 | PCI ID | Xe-Cores | XVE / XMX 引擎 | GDDR6 显存 | 位宽 / 带宽 | 加速器适配要点 |
|---|---|---|---|---|---|---|
| **Intel Arc A770** | `0x56a0` | **32** | 512 / 512 | **16 GB**（或 8 GB） | 256-bit / ~512–560 GB/s | 2 的幂次核心数（32）；16 GB 版本适合较大 KV Cache 与单卡 14B INT4 推理 |
| **Intel Arc A750** | `0x56a1` | **28**（7/8） | 448 / 448 | **8 GB** | 256-bit / ~512 GB/s | 非 2 的幂次核心数（28），内核按 `max_compute_units` 动态调度；混卡 TP 受限于 8 GB 最小卡 |

---

## 2. 仓库结构与上游依赖

```text
vLLM-Intel-A7X0/
├── VERSION                      # 项目版本号（遵循 x.xxx.y 十进制进位规范）
├── UPSTREAM_VERSIONS.lock       # 上游仓库地址与锁定 Commit 清单
├── changlog/                    # 每次更新日志（与对应 Git Commit Message 一致）
├── python/vllm_intel_a7x0/      # 自研 OOT 插件（平台识别、线性/Norm/Attention 路由、多卡/诊断）
├── csrc/a7x0/                   # 面向 DG2/ACM-G10 的自研 SYCL/ESIMD 原生扩展源码
├── patches/                     # 面向 vllm 与 vllm-xpu-kernels 的最小化补丁队列
├── benchmarks/                  # 内核数值精度/GDDR6 带宽基准与 vLLM Serving 吞吐规划工具
├── docs/ARCHITECTURE_ZH.md      # 三层混合加速架构与多卡异构切分设计详解
├── scripts/                     # 上游同步、Monorepo 校验、补丁应用、主机健康检查与编译脚本
├── docker/Dockerfile.a7x0       # Intel Deep Learning Essentials (oneAPI 2026.x) + DG2 AOT 容器构建文件
├── .github/workflows/ci.yml     # 自动化 Monorepo / 补丁干跑 / 单测 / 仿真基准 CI
├── tests/                       # 纯 Python 单元测试（Mock torch.xpu / sysfs 全链路校验）
└── third_party/
    ├── vllm/                    # vllm-project/vllm (v0.34.0)
    ├── vllm-xpu-kernels/        # vllm-project/vllm-xpu-kernels (v0.1.17，替代已归档 IPEX)
    ├── oneDNN/                  # uxlfoundation/oneDNN (v3.14.2，支持 DG2 FP16/W4A16 GEMM)
    ├── sycl-tla/                # intel/sycl-tla (vllm-xpu-kernels 锁定版本)
    └── llm-scaler/              # intel/llm-scaler (多卡 Arc ESIMD 与多卡补丁参考)
```

---

## 3. 核心适配设计

针对当前上游 `vllm` (`v0.34.0`) 与 `vllm-xpu-kernels` (`v0.1.17`) 默认偏向 `PVC` / `Battlemage (Xe2)` / `Xe3` 的现状，本加速器实现三层混合适配（详见 [docs/ARCHITECTURE_ZH.md](docs/ARCHITECTURE_ZH.md)）：

1. **OOT 插件层 (`python/vllm_intel_a7x0`)**：
   - 自动识别 Arc A770 / A750 (`DG2` / `ACM-G10`)；核显共存时自动将 `NON_A7X0` 核显排除出活跃拓扑并提示配置 `ZE_AFFINITY_MASK`。
   - 收敛 `bfloat16 -> float16`，声明 `supports_fp8() = False` / `supports_fp64() = False`，禁用 `use_fp64_gumbel` 与 `VLLM_TRITON_USE_TD`；**支持矩阵与 Fail-Fast 防呆**：原生支持 `FP16`、`W4A16`（`awq`/`gptq`/`moe_wna16`/`compressed-tensors` WNA16/`inc` INT4）与静态 per-tensor/channel `FP8 W8A16`（oneDNN `XPUW8A16FP8LinearKernel`）；对 DG2 缺失硬件能力的 `mxfp4`/`mxfp8`、W8A8 FP8、Block-FP8、FP8 MoE、INC W4A8 及 `fp8*`/`bfloat16` KV Cache 直接抛出 `ValueError` Fail-Fast 报错，同时在线性/MoE Oracle 注入防御回退护栏。
   - 通过 OOT 注册 `"QwenGatedDeltaNetAttention"`、`"SiluAndMul"` 与 `"RMSNorm"`（保留原 `.name` 以兼容 Inductor），并钩挂 `RotaryEmbedding.forward_xpu` 与 `XPUwNa16LinearKernel.process_weights_after_loading`；默认保持 Inductor 上游编译策略（设 `VLLM_A7X0_ESIMD_CUSTOM_OPS=1` 可选加入自定义算子），默认关闭存在稳定性风险的 DG2 静态 XPU Graph（`cudagraph_mode=NONE`）。
   - 多卡时通过 [`multi_gpu.py`](python/vllm_intel_a7x0/multi_gpu.py) 按 `ZE_AFFINITY_MASK` 与 PCIe `IORESOURCE_PREFETCH` 探测 ReBAR / KMD（`xe` vs `i915`），按 `TP * PP` 每个 Stage 的瓶颈显存自动计算 `VLLM_PP_LAYER_PARTITION`，并配置 `CCL_ZE_ENABLE=1` / `CCL_ZE_IPC_EXCHANGE=sockets`。
2. **原生 DG2 SYCL/ESIMD 扩展 (`csrc/a7x0`)**：
   - `_a7x0_C` 提供 `esimd_gemv_w4a16`（支持对称及由 [`linear_dispatch.py`](python/vllm_intel_a7x0/linear_dispatch.py) 自动预打包的 K-packed 非对称 Zero-Point）、`esimd_gemv_fp16`（按 28 vs 32 Xe-cores 动态 split-K）、`esimd_fused_add_rmsnorm` / `esimd_rmsnorm`（128-GRF VL=128/64/16）、`esimd_silu_and_mul` / `esimd_rotary_embedding`，以及原生 Xe-HPG SIMD16 SLM Split-K 解码 `paged_attn_decode`（strided `NHD` 布局，`head_size_v == head_size`）。
3. **最小化上游补丁 (`patches/`)**：
   - `vllm-xpu-kernels` 增加 `acm-g10`/`dg2` AOT 探测、`setup.py` FA2/XE2 目标门控、离线 `third_party/oneDNN` 缓存覆盖转发（`FETCHCONTENT_SOURCE_DIR_ONEDNN`）、`grouped_gemm`/`attn` 接口 `utils.h` 路径修复、以及 MoE `routed_scaling_factor` `float` 缩窄与 DG2 融合采样内核编译门控；`vllm` 注入 `supports_triton_2d_block_io` 门控、显存对齐、作用域限定到 DG2 的 `all_reduce` clone、`prepare_w4a16_esimd_cache` / `supports_xpu_graph` / KV Cache dtype 门控，以及 **Triton Unified Attention / FusedMoE DG2 128-GRF 配置**（`num_stages=1`, `num_warps=2/4`）。

---

## 4. 主机检查、编译与测试

> 本仓库不预置二进制编译产物；请在使用前确保主机已安装 Intel GPU 驱动（推荐 `xe` KMD 或最新 `i915` + `level-zero`、`libze-dev`、`intel-ocloc`、`intel-opencl-icd`）、开启 BIOS **Above 4G Decoding & ReBAR** 并加载 Intel Deep Learning Essentials / oneAPI 2026.x（容器构建默认基于 `intel/deep-learning-essentials:2026.0.0-devel-ubuntu24.04`，并在 `setvars.sh` 后自动将 venv 运行时库置于 `LD_LIBRARY_PATH` 最前；原生 `_a7x0_C` 扩展使用 `CC=icx CXX=icpx` 编译）。

### 4.1 运行主机健康检查（不触发编译）

```bash
bash scripts/check_host_a7x0.sh
PYTHONPATH=python python3 -B -m vllm_intel_a7x0.doctor
```

### 4.2 主机原生编译 / Docker 构建

```bash
source /opt/intel/oneapi/setvars.sh
bash scripts/build_a7x0.sh
# 或通过 Docker：
docker build -f docker/Dockerfile.a7x0 -t vllm-intel-a7x0:latest .
```

### 4.3 运行逻辑单元测试与仿真/实机基准

```bash
# 全量纯 Python 单元测试 + 补丁累计干跑与 AST 验证（无需 GPU）
python3 -B scripts/verify_monorepo.py
bash scripts/apply_patches.sh --check
python3 -B -m unittest discover -s tests -v

# 离线仿真 Roofline 基准与动态拓扑 Serving 规划（无需 GPU）
python3 -B benchmarks/bench_a7x0_kernels.py --simulate --sku A770
python3 -B benchmarks/bench_a7x0_serving.py --profile mixed-pp2 --dry-run

# 配备 Arc A7X0 GPU 与 _a7x0_C 的主机运行实机算子精度与 GDDR6 带宽压测：
python3 -B benchmarks/bench_a7x0_kernels.py
```

### 4.4 在线推理对照基准

基准比较本项目的 A7X0 实现与同版本的上游 vLLM Intel XPU 发行版。首次基准使用 vLLM `0.34.0+xpu` 和官方 `vllm-xpu-kernels 0.1.17` 作为对照。两端在同一台主机、同一张独显上依次运行，同一时段只启动一个推理引擎。[上游 Intel XPU 安装文档](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)

**固定模型与配置**

- 4-bit 基准的两端以只读方式挂载同一份 Google 官方 [`gemma-4-E4B-it-qat-w4a16-ct`](https://huggingface.co/google/gemma-4-E4B-it-qat-w4a16-ct) 权重。测试锁定 revision `6cd26aaa2357fb2bad8c51699a7558a4d1a965bb`，保留 QAT W4A16 Compressed Tensors 格式、官方 tokenizer 和聊天模板。`model.safetensors` SHA-256 为 `19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d`。
- 8-bit 基准使用由 Google 官方 [`gemma-4-E4B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized) revision `476025a01dbf99361c062bbeca3d6a76bb4c4566` 本地转换的静态 FP8 W8A16。把 W4A16 版中对应的同一组线性层换为 E4M3FN 权重，按输出通道使用对称 FP32 缩放因子 `max(abs(weight)) / 448`。保留官方未量化张量、tokenizer 和聊天模板。两端共用同一份转换产物，记录源文件及转换产物的 SHA-256。
- 两端统一使用单卡、文本模式、FP16 运行精度、`TRITON_ATTN`、eager 模式、768 MiB KV 缓存（`kv_cache_memory_bytes=805306368`）、32,768 tokens 上下文（`max_model_len=32768`）、`max_num_seqs=10`、`max_num_batched_tokens=1024` 和 `--generation-config vllm`。关闭前缀缓存、投机解码和 XPU 融合采样器。固定 PyTorch、Triton、驱动和设备可见性，并记录两端的版本与启动参数。
- 如果 A750 需要将官方 BF16 的逐层嵌入表放在系统内存，两端须应用同一兼容改动并在结果中注明。原版的启动失败、超时或生成错误应单独记录。兼容条件不同、权重不同或有失败样本时，不计算加速倍率。
- 如果上游默认 Triton 注意力在 A750 上超出 64 KiB 共享内存上限，可补测上游兼容组。Gemma 4 的 FP16、256/512 维注意力头统一使用 `TILE_SIZE=16`、`num_warps=2`、`num_stages=1`，与本项目的 DG2 配置一致。结果须独立标注「上游 XPU + DG2 兼容」，并保留官方默认配置的失败记录。

**固定请求**

通过 `/v1/chat/completions` 发送同一条请求。两端使用相同的 `model` 名称。32K 是配置的上下文窗口，输入长度以模板化后的实际 token 数为准。以下参数要求每条成功请求生成 64 个输出 tokens，并关闭思考模式。

```json
{
  "model": "gemma-4-E4B-it",
  "messages": [{"role": "user", "content": "Explain how a refrigerator moves heat from a cold compartment into a warmer room. Start with a one-sentence summary, then describe the compressor, condenser, expansion valve, and evaporator in that order. Write in plain English."}],
  "temperature": 0,
  "top_p": 1,
  "seed": 42,
  "max_tokens": 64,
  "ignore_eos": true,
  "chat_template_kwargs": {"enable_thinking": false},
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

**执行与统计**

1. 从同一客户端依次测试并发 **1** 和 **10**。每种并发先按同样的负载预热一轮，再测三轮。并发 1 每轮发送一条请求。并发 10 每轮同时发出十条相同请求，等待本轮全部结束后再开始下一轮。
2. **TTFT** 是从客户端发起请求到收到首个非空内容增量的时间。跳过角色、空增量和用量消息，报告全部有效请求的 p50 与 p95，单位为毫秒。
3. **每条请求的生成 TPS** 用 `(该请求的输出 tokens − 1) / (该请求的末次非空内容时间 − 首次非空内容时间)`。并发 1 报告三条请求的中位数。并发 10 按轮和请求编号逐条报告 TTFT、生成 TPS 和实际输出 tokens，并报告全部有效请求的生成 TPS 中位数及最小值。
4. 每条请求独立设置 `max_tokens=64`，从该请求的流式用量消息读取 `completion_tokens` 和 `prompt_tokens`。并发 10 的每轮表格应有十条记录，失败或超时的请求也单独记录。校验每条成功请求实际输出 64 tokens。

### 4.5 在 A750 上用 llama.cpp 运行 Gemma 4 E4B INT8

单用户流式生成可使用 [llama.cpp b12359 的 Linux Vulkan 构建](https://github.com/ggml-org/llama.cpp/releases/tag/b12359)和[配套 Q8_0 权重](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/tree/8903cb408c7df39cde2ed15fac397e6d7be92951)。启动脚本选择 Arc 独显，将逐层词嵌入表放在系统内存，使用 32K 上下文和一个请求槽。第二个 GGUF 参数启用 MTP，每次最多提议 3 个 token，由主模型验证。

```bash
LLAMA_SERVER=/path/to/llama-server scripts/serve_gemma_q8_llamacpp.sh \
  /models/gemma-4-E4B-it-Q8_0.gguf /models/mtp-gemma-4-E4B-it-Q8_0.gguf
# 服务默认监听 127.0.0.1:8000，在另一终端测量单请求生成速度
python3 -B benchmarks/bench_a7x0_gemma.py --concurrency 1
```

### 4.6 在 Colab A100 上生成 Gemma 4 E4B 的 vLLM W8A8 权重

在已登录的 Colab CLI 中运行以下命令。转换器会下载固定版本的 Google BF16 检查点，在 A100 上将文本线性层按输出通道对称量化为 INT8，保留原始嵌入和归一化张量，并输出两个分片的 SHA-256。

```bash
colab run --gpu A100 --keep --timeout 7200 -s gemma-w8a8 \
  scripts/quantize_gemma_e4b_w8a8.py --from-hub --device cuda --output /content/gemma-w8a8
colab download -s gemma-w8a8 /content/gemma-w8a8/SHA256SUMS ./SHA256SUMS
```

取回分片、核对校验和后，用 `colab stop -s gemma-w8a8` 释放会话。用含原生扩展的 vLLM 加载该检查点时，DG2 会选择 `DG2Int8LinearKernel`，逐 token 动态量化激活，在 XMX 上执行带符号 INT8 乘加并用 INT32 累加。

本次 A750 部署将第一分片保存在内置盘，第二分片的压缩副本保存在工作机。A750 重启后，在工作机运行以下命令恢复内存盘中的第二分片，再启动服务。

```bash
scripts/restore_gemma_w8a8_shared.sh /path/to/gemma-4-E4B-it-W8A8 root@A750
ssh root@A750 systemctl start vllm-gemma-w8a8
```

---

## 5. 量化支持矩阵、环境变量与典型部署

### 量化与 KV Cache 支持策略

| 类别 | 状态 | 说明 |
|---|---|---|
| `compressed-tensors` 对称 INT8 W8A8 | **支持** | 权重按输出通道缩放，激活按 token 缩放。原生 XMX 路径要求 K 是 32 的倍数、N 是 8 的倍数，且 K ≤ 131071 |
| `FP16` / `W4A16` (`awq`, `gptq`, `moe_wna16`, `compressed-tensors` WNA16, `inc` INT4) | **支持** | Decode `M<=4` 优先走 ESIMD GEMV，Prefill 走 oneDNN W4A16/FP16 与 128-GRF Triton MoE |
| 静态 per-tensor / per-channel `FP8 W8A16`（如部分 `fp_quant`/oneDNN 检查点路径禁用后仅保留 `XPUW8A16FP8LinearKernel`） | **部分支持** | 通过 oneDNN `fp8_gemm_w8a16.h` 反量化执行，非硬件 FP8 XMX |
| `mxfp4` / `mxfp8` / W8A8 FP8 / Block-FP8 / FP8 MoE / INC W4A8 | **Fail-Fast 拒绝** | `verify_quantization` 与 `_validate_a7x0_kv_and_quant` 抛出明确 `ValueError` |
| `fp8*` / `bfloat16` KV Cache | **Fail-Fast 拒绝** | DG2 仅支持 `auto` / `float16` KV Cache；`turboquant_*` 可按配置选择 |

### 环境变量一览

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `VLLM_A7X0_FORCE_ENABLE` | `0` | 设为 `1` 时强制启用 `ArcA7X0Platform`（默认仅在检测到 A750/A770/DG2 时激活） |
| `VLLM_A7X0_ENABLE_ESIMD_GEMV` | `1` | 解码小 Batch (`M<=4`) 时将 FP16/W4A16 线性层路由至 ESIMD GEMV，预填充保留 oneDNN |
| `VLLM_A7X0_ESIMD_RMSNORM` | `1` | 解码小 Batch (`M<=8`) 时将 FP16 RMSNorm/Add-RMSNorm 路由至 ESIMD 内核 |
| `VLLM_A7X0_PARALLEL_RMSNORM_SHAPES` | 未设置 | A750 在 `1≤M≤8, K=2560` 时使用行内并行归约。可在启动前用逗号分隔的形状覆盖默认选择，例如 `rms:1x2560,fused:4x3584`。空字符串强制串行归约。 |
| `VLLM_A7X0_ESIMD_ACT_ROPE` | `1` | 解码小 Batch (`M<=8`) 时将 FP16 SwiGLU (`silu_and_mul`) 与 NeoX/GPT-J RoPE 路由至 ESIMD 内核 |
| `VLLM_A7X0_ESIMD_CUSTOM_OPS` | `0` | 设为 `1` 后向 `compilation_config.custom_ops` 追加 `+rms_norm` 与 `+silu_and_mul` |
| `VLLM_A7X0_USE_CUSTOM_ATTN` | `0` | 设为 `1` 后可实验性将纯 FP16 解码 Attention 路由至 `_a7x0_C.paged_attn_decode` |
| `VLLM_A7X0_ENABLE_XPU_GRAPH` | `0` | 默认禁用 DG2 上不稳定的静态 XPU Graph (`cudagraph_mode=NONE`)，设为 `1` 可实验开启 |
| `VLLM_A7X0_AUTO_FP16` | `1` | 自动将配置中的 `bfloat16` 转换为 `float16`（设 `0` 则严格拒收 `bfloat16`） |
| `VLLM_A7X0_ASSUME_NO_P2P` | `0` | 设为 `1`（或检测到 ReBAR 关闭）时自动注入 `CCL_ZE_IPC_EXCHANGE=sockets` |
| `VLLM_A7X0_STRICT_BACKEND` | `0` | 设为 `1` 时对不受支持的 `FLASH_ATTN` 直接报错而非静默回退为 `TRITON_ATTN` |
| `VLLM_A7X0_CPU_PLE` | `auto` | 超大未量化逐层词表（如官方 Gemma 4 E4B 5.25 GiB `embed_tokens_per_layer`）驻留主机内存开关：`auto` 在 8 GiB A750 上自动启用，`1` 强制开启，`0` 关闭 |
| `VLLM_A7X0_CPU_PLE_DTYPE` | `auto` | 主机驻留 PLE 权重存储精度（`auto` 保留官方 checkpoint 的 `bfloat16` 权重并在查表后转回运行精度，或显式设为 `bf16`/`fp16`/`fp32`） |
| `VLLM_A7X0_TRITON_PREFILL_CHUNK_Q` | `auto` | 长上下文因果 2D Prefill（如 32k Gemma 4 512-head 全局注意力）查询子分块上限：`auto` 按 `VLLM_A7X0_TRITON_PREFILL_WORK_BUDGET`（默认 `134217728`）自适应切分并由 `VLLM_A7X0_PREFILL_SYNC_PER_CHUNK=1` 逐块排空队列，防止 `i915` `Fence expiration time out` 卡死；设 `0` 可关闭 |
| `VLLM_A7X0_I915_MAX_BATCHED_TOKENS` / `VLLM_A7X0_I915_ALLOW_ASYNC_SCHED` | `auto` / `0` | 检测到 Linux `i915` 长上下文部署时自动关闭重叠 `async_scheduling`（`max_model_len>=8192`）并在短 `ccs*` 超时下将非多模态 `max_num_batched_tokens` 钳位至 `512`（`max_model_len>=16384`），可显式设 `0` / `1` 覆盖 |
| `VLLM_A7X0_GDN_MODE` | `xpu_triton` | Qwen GatedDeltaNet 注意力路由模式（`xpu_triton` 或 `cuda` fallback） |
| `ZE_ENABLE_PCI_ID_ORDERING` / `ZE_AFFINITY_MASK` | `1` / 未设置 | 锁定 Level Zero PCI 设备序并可屏蔽集显（核显共存时推荐仅保留独显 ID） |
| `CCL_ATL_TRANSPORT` / `CCL_ZE_ENABLE` / `CCL_ZE_IPC_EXCHANGE` | `ofi` / `1` / `sockets`(按需) | 多卡 oneCCL 传输与无 P2P 主板安全 IPC 开关 |

### 统一启动与容量评估 CLI (`vllm-a7x0`)

```bash
# 评估 14B W4A16 模型在 A770-16G + A750-8G 混卡下的显存占用、KV 并发上限与自动 PP 分层：
vllm-a7x0 plan --params-b 14 --quant w4a16 --layers 48 --sku A770-16G+A750-8G --context-len 4096

# 自动注入全部 DG2 安全环境变量并生成/启动 vllm serve 命令（支持前置透传参数与覆盖去重）：
vllm-a7x0 serve --dtype float16 --max-model-len 4096 Qwen/Qwen2.5-14B-Instruct-AWQ --dry-run
```

### 典型启动示例

- **单卡 Arc A770 16GB / A750 8GB**：
  ```bash
  vllm serve <MODEL> --dtype float16 --attention-backend TRITON_ATTN \
    --max-model-len 4096 --gpu-memory-utilization 0.90
  ```
- **双卡同型号（2× Arc A770 16GB 或 2× Arc A750 8GB，Tensor Parallel）**：
  ```bash
  vllm serve <MODEL> --dtype float16 --attention-backend TRITON_ATTN \
    --tensor-parallel-size 2 --max-model-len 8192
  ```
- **异构混卡（Arc A770 16GB + Arc A750 8GB，自动加权 Pipeline Parallel 分层）**：
  ```bash
  vllm serve <MODEL> --dtype float16 --attention-backend TRITON_ATTN \
    --pipeline-parallel-size 2 --tensor-parallel-size 1 --max-model-len 4096
  ```


