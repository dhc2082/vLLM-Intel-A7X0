#!/usr/bin/env bash
# Native build helper for Intel Arc A770 / A750 host (requires oneAPI + XPU PyTorch).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VLLM_A7X0_VENV:-$ROOT_DIR/.venv}"

if [[ -n "${ONEAPI_ROOT:-}" && -f "$ONEAPI_ROOT/setvars.sh" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1 || true
  set -u
elif [[ -f /opt/intel/oneapi/setvars.sh ]]; then
  # shellcheck disable=SC1091
  set +u
  source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || true
  set -u
fi

echo "==> Applying A7X0 patches to third_party trees"
bash "$ROOT_DIR/scripts/apply_patches.sh"

# Force XPU backend & offline vendored sources for oneDNN / SYCL-TLA
export VLLM_TARGET_DEVICE="xpu"
export VLLM_WORKER_MULTIPROC_METHOD="spawn"
export VLLM_CUTLASS_SRC_DIR="$ROOT_DIR/third_party/sycl-tla"
export FETCHCONTENT_SOURCE_DIR_ONEDNN="$ROOT_DIR/third_party/oneDNN"

# Target Alchemist DG2 / ACM-G10 (Arc A770 32 Xe-cores & Arc A750 28 Xe-cores)
export VLLM_XPU_AOT_DEVICES="${VLLM_XPU_AOT_DEVICES:-acm-g10,acm-g11,dg2}"
export VLLM_A7X0_AOT_DEVICES="${VLLM_A7X0_AOT_DEVICES:-$VLLM_XPU_AOT_DEVICES}"
export TORCH_XPU_ARCH_LIST="${TORCH_XPU_ARCH_LIST:-$VLLM_A7X0_AOT_DEVICES}"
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

echo "==> Installing PyTorch XPU & vLLM XPU dependencies BEFORE local builds"
# Note: third_party/vllm/requirements/xpu.txt pins upstream vllm_xpu_kernels==0.1.17;
# installing it before building ./third_party/vllm-xpu-kernels ensures upstream
# wheels never overwrite our DG2-patched kernel build.
uv pip install --python "$VENV_DIR/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/xpu \
  --extra-index-url https://wheels.vllm.ai/xpu/ \
  -r "$ROOT_DIR/third_party/vllm-xpu-kernels/requirements.txt" \
  -r "$ROOT_DIR/third_party/vllm/requirements/xpu.txt"

# Keep PyTorch XPU's wheel Intel SYCL/UR runtime libraries ahead of older
# system oneAPI paths injected by setvars.sh (fixes UR loader mismatches).
export LD_LIBRARY_PATH="$VENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "==> Building patched third_party/vllm-xpu-kernels for DG2/A7X0"
pushd "$ROOT_DIR/third_party/vllm-xpu-kernels" >/dev/null
uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps --force-reinstall -e .
popd >/dev/null

echo "==> Building patched third_party/vllm (VLLM_TARGET_DEVICE=xpu)"
pushd "$ROOT_DIR/third_party/vllm" >/dev/null
uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e .
popd >/dev/null

echo "==> Building vllm-intel-a7x0 (OOT plugin + _a7x0_C DG2 ESIMD extension)"
pushd "$ROOT_DIR" >/dev/null
CC=icx CXX=icpx uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps -e .
popd >/dev/null

echo "==> Verifying DG2 vllm_xpu_kernels & _a7x0_C symbols"
"$VENV_DIR/bin/python" -c "import torch, vllm_xpu_kernels, vllm_xpu_kernels._xpu_C, vllm_intel_a7x0._a7x0_C; assert hasattr(torch.ops._xpu_C, 'is_dg2'); print('[OK] is_dg2 and _a7x0_C symbols active')"

echo "Build complete. Activate via: source $VENV_DIR/bin/activate"
echo "If running in a shell with oneAPI setvars sourced, ensure: export LD_LIBRARY_PATH=\"$VENV_DIR/lib:\${LD_LIBRARY_PATH:-}\""
