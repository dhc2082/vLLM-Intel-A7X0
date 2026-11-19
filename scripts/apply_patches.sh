#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="apply"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--check | --reverse]

Applies (or dry-checks / reverses) A7X0 patches under patches/ onto
third_party/vllm-xpu-kernels and third_party/vllm.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      MODE="check"
      shift
      ;;
    --reverse)
      MODE="reverse"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

apply_dir_patches() {
  local target_dir="$1"
  local patch_dir="$2"

  if [[ ! -d "$patch_dir" ]]; then
    return 0
  fi

  shopt -s nullglob
  local patches=("$patch_dir"/*.patch)
  shopt -u nullglob

  for p in "${patches[@]}"; do
    local rel_p="${p#"$ROOT_DIR"/}"
    case "$MODE" in
      check)
        if patch -d "$target_dir" -p1 --forward --dry-run -s < "$p" >/dev/null 2>&1; then
          echo "[OK][dry-run] $rel_p -> ${target_dir#"$ROOT_DIR"/}"
        elif patch -d "$target_dir" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
          echo "[OK][already-applied] $rel_p -> ${target_dir#"$ROOT_DIR"/}"
        else
          echo "[FAIL] $rel_p does not apply cleanly to ${target_dir#"$ROOT_DIR"/}" >&2
          patch -d "$target_dir" -p1 --forward --dry-run < "$p" || true
          exit 1
        fi
        ;;
      reverse)
        if patch -d "$target_dir" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
          patch -d "$target_dir" -p1 -R < "$p"
          echo "[REVERSED] $rel_p"
        else
          echo "[SKIP] $rel_p not currently applied"
        fi
        ;;
      apply)
        if patch -d "$target_dir" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
          echo "[SKIP] $rel_p already applied"
        else
          patch -d "$target_dir" -p1 --forward < "$p"
          echo "[APPLIED] $rel_p"
        fi
        ;;
    esac
  done
}

apply_dir_patches "$ROOT_DIR/third_party/vllm-xpu-kernels" "$ROOT_DIR/patches/vllm-xpu-kernels"
apply_dir_patches "$ROOT_DIR/third_party/vllm" "$ROOT_DIR/patches/vllm"
