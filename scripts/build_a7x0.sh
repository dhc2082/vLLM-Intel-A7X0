#!/usr/bin/env bash
# User-invoked build script for Intel Arc A770 / A750 (ACM-G10 / DG2 / Xe-HPG).
# NOTE: Per agents.md, this script is provided for the user to execute on their
# A7X0 host with Intel oneAPI DPC++ & Intel GPU drivers installed.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"

if [[ ! -f "$ONEAPI_SETVARS" ]]; then
  echo "ERROR: Intel oneAPI setvars.sh not found at $ONEAPI_SETVARS" >&2
  echo "Install Intel oneAPI Base Toolkit / OMIX before compiling." >&2
  exit 1
fi

# shellcheck source=/dev/null
source "$ONEAPI_SETVARS" --force

# Apply A7X0 patches to vendored upstream trees
bash "$ROOT_DIR/scripts/apply_patches.sh"

# Offline sources from Monorepo third_party/
export VLLM_TARGET_DEVICE="xpu"
export VLLM_WORKER_MULTIPROC_METHOD="spawn"
export VLLM_CUTLASS_SRC_DIR="$ROOT_DIR/third_party/sycl-tla"
export FETCHCONTENT_SOURCE_DIR_ONEDNN="$ROOT_DIR/third_party/oneDNN"

# Target Alchemist DG2 / ACM-G10 (Arc A770 32 Xe-cores & Arc A750 28 Xe-cores)
export VLLM_XPU_AOT_DEVICES="${VLLM_XPU_AOT_DEVICES:-acm-g10,acm-g11,dg2}"
export VLLM_XPU_ENABLE_XE2="${VLLM_XPU_ENABLE_XE2:-OFF}"
export VLLM_XPU_ENABLE_XE3P="${VLLM_XPU_ENABLE_XE3P:-OFF}"
export BUILD_SYCL_TLA_KERNELS="${BUILD_SYCL_TLA_KERNELS:-OFF}"
export FA2_KERNELS_ENABLED="${FA2_KERNELS_ENABLED:-OFF}"
export GDN_KERNELS_ENABLED="${GDN_KERNELS_ENABLED:-OFF}"
export MQA_LOGITS_KERNELS_ENABLED="${MQA_LOGITS_KERNELS_ENABLED:-OFF}"
export MHC_KERNELS_ENABLED="${MHC_KERNELS_ENABLED:-OFF}"

# Enable native _a7x0_C SYCL/ESIMD extension build
export VLLM_A7X0_BUILD_NATIVE="${VLLM_A7X0_BUILD_NATIVE:-1}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  uv venv --python 3.12 "$VENV_DIR"
fi

echo "==> Installing PyTorch XPU & vLLM XPU dependencies"
uv pip install --python "$VENV_DIR/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/xpu \
  --extra-index-url https://wheels.vllm.ai/xpu/ \
  -r "$ROOT_DIR/third_party/vllm-xpu-kernels/requirements.txt"

echo "==> Building patched third_party/vllm-xpu-kernels for DG2/A7X0"
pushd "$ROOT_DIR/third_party/vllm-xpu-kernels" >/dev/null
uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e .
popd >/dev/null

echo "==> Building patched third_party/vllm (VLLM_TARGET_DEVICE=xpu)"
pushd "$ROOT_DIR/third_party/vllm" >/dev/null
uv pip install --python "$VENV_DIR/bin/python" --index-strategy unsafe-best-match \
  -r requirements/xpu.txt
uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e .
popd >/dev/null

echo "==> Building vllm-intel-a7x0 (OOT plugin + _a7x0_C DG2 ESIMD extension)"
pushd "$ROOT_DIR" >/dev/null
uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e .
popd >/dev/null

echo "Build complete. Activate via: source $VENV_DIR/bin/activate"
