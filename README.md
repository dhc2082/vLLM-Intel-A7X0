# vLLM-Intel-A7X0

面向 **Intel® Arc™ A7X0 系列独立显卡（Arc A770 / Arc A750，Alchemist `ACM-G10` / `DG2` / `Xe-HPG` 架构）** 的 vLLM 推理加速器 Monorepo。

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
├── docker/Dockerfile.a7x0       # Intel OMIX / oneAPI 2026.x + DG2 AOT 容器构建文件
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
   - 自动识别 Arc A770 / A750 (`DG2` / `ACM-G10`)，覆盖多卡混插（如 `A770 + A750`）与核显共存的平台探测冲突。
   - 收敛 `bfloat16 -> float16`，声明 `supports_fp8() = False`，禁用 `use_fp64_gumbel` 与 `VLLM_TRITON_USE_TD`，并将缺失硬件加速的 W8A8 FP8 / MXFP4 / MXFP8 线性与 MoE 内核安全回退到 W8A16 / Emulation / Triton。
   - 为 `QwenGatedDeltaNetAttention`、`RMSNorm` 与 `SiluAndMul` 注册 OOT 覆写；默认关闭存在稳定性问题的 DG2 XPU Graph（`support_static_graph_mode() = False`）。
   - 多卡混插时，通过 [`multi_gpu.py`](python/vllm_intel_a7x0/multi_gpu.py) 探测 PCIe ReBAR / KMD（`xe` vs `i915`），并在 PP>1 时自动计算显存加权的 `VLLM_PP_LAYER_PARTITION` 与安全的 oneCCL 参数。
2. **原生 DG2 SYCL/ESIMD 扩展 (`csrc/a7x0`)**：
   - `_a7x0_C` 提供 `esimd_gemv_w4a16`（兼容对称/非对称 Zero-Point）、`esimd_gemv_fp16`（按 28 vs 32 Xe-cores 动态 split-K）、`esimd_fused_add_rmsnorm` / `esimd_rmsnorm`（128-GRF VL=256/128/64/16）、`esimd_silu_and_mul` / `esimd_rotary_embedding`，以及原生 Xe-HPG SIMD16 SLM Split-K 解码 `paged_attn_decode`（strided `NHD` 布局）。
3. **最小化上游补丁 (`patches/`)**：
   - `vllm-xpu-kernels` 增加 `acm-g10`/`dg2` AOT 探测与 `setup.py` FA2/XE2 目标门控；`vllm` 注入 `supports_triton_2d_block_io` 门控、显存对齐、`all_reduce` clone、线性层/量化防呆回退，以及 **Triton Unified Attention / FusedMoE DG2 128-GRF 配置**（`num_stages=1`, `num_warps=2/4`）。

---

## 4. 主机检查、编译与测试

> 本仓库不预置二进制编译产物；请在使用前确保主机已安装 Intel GPU 驱动（推荐 `xe` KMD 或最新 `i915` + `level-zero`）、开启 BIOS **Above 4G Decoding & ReBAR** 并加载 Intel oneAPI 2026.x / Intel OMIX。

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
# 全量纯 Python 单元测试 + 补丁干跑与 AST 验证（无需 GPU）
python3 -B scripts/verify_monorepo.py
bash scripts/apply_patches.sh --check
python3 -B -m unittest discover -s tests -v

# 离线仿真 Roofline 基准（无需 GPU）
python3 -B benchmarks/bench_a7x0_kernels.py --simulate --sku A770
python3 -B benchmarks/bench_a7x0_serving.py --profile mixed-pp2 --dry-run

# 配备 Arc A7X0 GPU 与 _a7x0_C 的主机运行实机算子精度与 GDDR6 带宽压测：
python3 -B benchmarks/bench_a7x0_kernels.py
```

---

## 5. 常用环境变量与典型部署

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `VLLM_A7X0_ENABLE_ESIMD_GEMV` | `1` | 解码小 Batch (`M<=4`) 时将 FP16/W4A16 线性层路由至 ESIMD GEMV，预填充保留 oneDNN |
| `VLLM_A7X0_ESIMD_RMSNORM` | `1` | 解码小 Batch (`M<=8`) 时将 FP16 RMSNorm/Add-RMSNorm 路由至 ESIMD 内核 |
| `VLLM_A7X0_ESIMD_ACT_ROPE` | `1` | 解码小 Batch (`M<=8`) 时将 FP16 SwiGLU (`silu_and_mul`) 与 NeoX/GPT-J RoPE 路由至 ESIMD 内核 |
| `VLLM_A7X0_USE_CUSTOM_ATTN` | `0` | 设为 `1` 后可实验性将纯 FP16 解码 Attention 路由至原生 `_a7x0_C.paged_attn_decode` |
| `VLLM_A7X0_ENABLE_XPU_GRAPH` | `0` | 默认禁用 DG2 上不稳定的静态 XPU Graph (`cudagraph_mode=NONE`)，设为 `1` 可手动放行 |
| `VLLM_A7X0_AUTO_FP16` | `1` | 自动将配置中的 `bfloat16` 转换为 `float16` |
| `VLLM_A7X0_ASSUME_NO_P2P` | `0` | 设为 `1`（或检测到 ReBAR 关闭）时自动注入 `CCL_ZE_IPC_EXCHANGE=sockets` |

### 统一启动与容量评估 CLI (`vllm-a7x0`)

```bash
# 评估 14B W4A16 模型在 A770-16G + A750-8G 混卡下的显存占用、KV 并发上限与自动 PP 分层：
vllm-a7x0 plan --params-b 14 --quant w4a16 --layers 48 --sku A770-16G+A750-8G --context-len 4096

# 自动注入全部 DG2 安全环境变量并生成/启动 vllm serve 命令：
vllm-a7x0 serve Qwen/Qwen2.5-14B-Instruct-AWQ --dry-run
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


