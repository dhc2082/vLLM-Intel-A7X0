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
├── python/vllm_intel_a7x0/      # 自研 OOT 插件（平台识别、精度/后端路由、GDN/MoE 回退）
├── csrc/a7x0/                   # 面向 DG2/ACM-G10 的自研 SYCL/ESIMD 原生扩展源码
├── patches/                     # 面向 vllm 与 vllm-xpu-kernels 的最小化补丁队列
├── scripts/                     # 上游同步、Monorepo 校验、补丁应用与用户侧编译脚本
├── docker/Dockerfile.a7x0       # Intel OMIX / oneAPI 2026.x + DG2 AOT 容器构建文件
├── tests/                       # 纯 Python 单元测试（Mock torch.xpu 验证路由与硬件检测）
└── third_party/
    ├── vllm/                    # vllm-project/vllm (v0.34.0)
    ├── vllm-xpu-kernels/        # vllm-project/vllm-xpu-kernels (v0.1.17，替代已归档 IPEX)
    ├── oneDNN/                  # uxlfoundation/oneDNN (v3.14.2，支持 DG2 FP16/W4A16 GEMM)
    ├── sycl-tla/                # intel/sycl-tla (vllm-xpu-kernels 锁定版本)
    └── llm-scaler/              # intel/llm-scaler (多卡 Arc ESIMD 与多卡补丁参考)
```

---

## 3. 核心适配设计

针对当前上游 `vllm` (`v0.34.0`) 与 `vllm-xpu-kernels` (`v0.1.17`) 默认偏向 `PVC` / `Battlemage (Xe2)` / `Xe3` 的现状，本加速器实现三层混合适配：

1. **OOT 插件层 (`python/vllm_intel_a7x0`)**：
   - 自动识别 Arc A770 / A750 (`DG2` / `ACM-G10`)，覆盖多卡混插（如 `A770 + A750` 或 `Arc + 显示卡`）的平台探测冲突。
   - 对 A770 与 A750 统一禁用不稳定/低精度的 `bfloat16`，默认/强制收敛到原生 XMX 加速的 `float16`。
   - 正确声明 `supports_fp8() = False`（Alchemist 无硬件 FP8 XMX），优先导向 `oneDNN` `W4A16`（AWQ/GPTQ/INC）与 `FP16`。
   - 关闭 `VLLM_TRITON_USE_TD`（`Xe-HPG` 不具备 Xe-HPC/Xe2 的硬件 2D Block I/O 指令 `SPV_INTEL_2d_block_io`）。
   - 将仅支持 Xe2/Xe3 的 `FLASH_ATTN` 与引发 IGC DPAS 崩溃的 SYCL `QwenGatedDeltaNetAttention` 安全路由至 `TRITON_ATTN` / FLA Triton 后端。
2. **原生 DG2 SYCL/ESIMD 扩展 (`csrc/a7x0`)**：
   - 提供 `_a7x0_C` 设备架构/计算单元探测（区分 512 vs 448 XVE）以及面向 `acm-g10,dg2` 编译的 128-GRF ESIMD W4A16 解码 GEMV 内核源码。
3. **最小化上游补丁 (`patches/`)**：
   - 为 `vllm-xpu-kernels` 增加 `intel_gpu_dg2_g10/g11/g12` 支持与 `VLLM_XPU_ENABLE_XE2=OFF` 纯 DG2 AOT 编译链路。
   - 为 `vllm` 的 `triton_attn.py` 与 `fused_moe/utils.py` 增加 `supports_triton_2d_block_io()` 平台门控。

---

## 4. 用户侧编译与部署（需在配备 Intel Arc A7X0 与 oneAPI 的主机执行）

> 本仓库不预置编译产物；请在使用前确保主机已安装 Intel GPU 驱动（`xe` / `i915` + `level-zero`）及 Intel oneAPI 2026.x / Intel OMIX。

### 4.1 主机原生编译

```bash
source /opt/intel/oneapi/setvars.sh
bash scripts/build_a7x0.sh
```

### 4.2 Docker 构建

```bash
docker build -f docker/Dockerfile.a7x0 -t vllm-intel-a7x0:latest .
```

### 4.3 运行纯 Python 逻辑单元测试（无需 GPU / oneAPI）

```bash
python3 -B -m unittest discover -s tests -v
```

---

## 5. 环境诊断与推荐推理命令

### 5.1 运行硬件拓扑诊断

```bash
python3 -m vllm_intel_a7x0.doctor
# 或安装后直接执行：
vllm-a7x0-doctor
```

### 5.2 典型部署示例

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
- **异构混卡（Arc A770 16GB + Arc A750 8GB，推荐 Pipeline Parallel 避免显存木桶效应）**：
  ```bash
  vllm serve <MODEL> --dtype float16 --attention-backend TRITON_ATTN \
    --pipeline-parallel-size 2 --tensor-parallel-size 1 --max-model-len 4096
  ```

