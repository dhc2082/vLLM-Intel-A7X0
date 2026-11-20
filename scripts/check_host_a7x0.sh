#!/usr/bin/env bash
# Non-compiling host health verification script for Intel Arc A770 / A750 systems.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== Intel Arc A7X0 Host Environment Check ==="
echo "Host OS : $(uname -srm)"

# 1. Inspect PCI sysfs for Arc Alchemist GPUs (0x56a0=A770, 0x56a1=A750, 0x56a5=A580)
arc_found=0
if [[ -d /sys/bus/pci/devices ]]; then
  for dev in /sys/bus/pci/devices/*; do
    [[ -r "$dev/vendor" && -r "$dev/device" ]] || continue
    vendor="$(cat "$dev/vendor" 2>/dev/null || true)"
    devid="$(cat "$dev/device" 2>/dev/null || true)"
    if [[ "${vendor,,}" == "0x8086" && "${devid,,}" =~ ^0x56(a0|a1|a5|a6|90|91)$ ]]; then
      arc_found=$((arc_found + 1))
      bdf="$(basename "$dev")"
      drv="unknown"
      if [[ -L "$dev/driver" ]]; then
        drv="$(basename "$(readlink -f "$dev/driver")")"
      fi
      link_spd="$(cat "$dev/current_link_speed" 2>/dev/null || echo unknown)"
      link_wid="$(cat "$dev/current_link_width" 2>/dev/null || echo unknown)"
      echo "[OK] Found Arc DG2 GPU $bdf (id=$devid, kmd=$drv, pcie=${link_spd} x${link_wid})"
      if [[ "$drv" == "i915" ]]; then
        for ccs in "$dev"/drm/card*/engine/ccs*; do
          [[ -d "$ccs" ]] || continue
          p_ms="$(cat "$ccs/preempt_timeout_ms" 2>/dev/null || echo unknown)"
          h_ms="$(cat "$ccs/heartbeat_interval_ms" 2>/dev/null || echo unknown)"
          echo "     i915 $(basename "$ccs"): preempt_timeout_ms=${p_ms}, heartbeat_interval_ms=${h_ms}"
          if [[ "$p_ms" =~ ^[0-9]+$ && "$p_ms" -gt 0 && "$p_ms" -lt 5000 ]]; then
            echo "     [WARN] Short i915 preempt_timeout_ms (${p_ms}ms) can trigger fence timeouts on 32k prefill; consider switching to 'xe' KMD or raising ccs* timeouts."
          fi
        done
      fi
    fi
  done
fi

if [[ "$arc_found" -eq 0 ]]; then
  echo "[WARN] No Intel Arc DG2 (0x56a0/0x56a1) PCI device detected under /sys/bus/pci/devices."
fi

# 2. Check DRM render nodes and read/write permissions
if ls /dev/dri/renderD* >/dev/null 2>&1; then
  echo "[OK] DRM render nodes: $(ls -m /dev/dri/renderD*)"
  for rnode in /dev/dri/renderD*; do
    if [[ ! -r "$rnode" || ! -w "$rnode" ]]; then
      echo "[WARN] Missing rw permission on $rnode (add current user to 'render'/'video' group)."
    fi
  done
else
  echo "[WARN] No /dev/dri/renderD* nodes visible."
fi

# 3. Check oneAPI / SYCL / Python runtime availability (never compiles anything)
if command -v sycl-ls >/dev/null 2>&1; then
  echo "[OK] sycl-ls available:"
  sycl-ls 2>/dev/null | sed 's/^/     /' || true
else
  echo "[INFO] sycl-ls not in PATH (source /opt/intel/oneapi/setvars.sh before building or running)."
fi

if command -v icpx >/dev/null 2>&1; then
  echo "[OK] icpx: $(icpx --version | head -n 1)"
else
  echo "[INFO] icpx compiler not detected in current shell."
fi

# 4. Run Python plugin & sysfs ReBAR diagnostics if python3 is available
if command -v python3 >/dev/null 2>&1; then
  if PYTHONPATH="$ROOT_DIR/python:${PYTHONPATH:-}" python3 -B -c "import vllm_intel_a7x0.multi_gpu as mg; rep=mg.probe_pcie_rebar_and_driver(); print('[INFO] PCIe/ReBAR probes:', len(rep.devices), 'rebar_ok=', rep.all_rebar_enabled); [print('  [WARN]', w) for w in rep.warnings]" 2>/dev/null; then
    true
  fi
  echo "[OK] Running vllm_intel_a7x0.doctor:"
  PYTHONPATH="$ROOT_DIR/python:${PYTHONPATH:-}" python3 -B -m vllm_intel_a7x0.doctor || true
fi

echo "=== Host check finished ==="
