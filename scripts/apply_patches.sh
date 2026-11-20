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

stage_touched_files() {
  local target_dir="$1"
  local stage_dir="$2"
  shift 2
  local p line rel
  for p in "$@"; do
    while IFS= read -r line; do
      if [[ "$line" == "--- a/"* ]]; then
        rel="${line#--- a/}"
        rel="${rel%%$'\t'*}"
      elif [[ "$line" == "+++ b/"* ]]; then
        rel="${line#+++ b/}"
        rel="${rel%%$'\t'*}"
      else
        continue
      fi
      [[ "$rel" == "/dev/null" || -z "$rel" ]] && continue
      if [[ -e "$target_dir/$rel" && ! -e "$stage_dir/$rel" ]]; then
        mkdir -p "$stage_dir/$(dirname "$rel")"
        cp -a "$target_dir/$rel" "$stage_dir/$rel"
      fi
    done < "$p"
  done
}

apply_dir_patches() {
  local target_dir="$1"
  local patch_dir="$2"

  if [[ ! -d "$patch_dir" ]]; then
    return 0
  fi

  shopt -s nullglob
  local patches=("$patch_dir"/*.patch)
  shopt -u nullglob

  if [[ ${#patches[@]} -eq 0 ]]; then
    return 0
  fi

  local idx p rel_p
  case "$MODE" in
    check)
      local stage_dir
      stage_dir="$(mktemp -d)"
      stage_touched_files "$target_dir" "$stage_dir" "${patches[@]}"
      local reverse_candidates=()
      for p in "${patches[@]}"; do
        rel_p="${p#"$ROOT_DIR"/}"
        if patch -d "$stage_dir" -p1 --forward --dry-run -s < "$p" >/dev/null 2>&1; then
          patch -d "$stage_dir" -p1 --forward -s --no-backup-if-mismatch < "$p" >/dev/null
          echo "[OK][dry-run] $rel_p -> ${target_dir#"$ROOT_DIR"/}"
        elif patch -d "$stage_dir" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
          patch -d "$stage_dir" -p1 -R -s --no-backup-if-mismatch < "$p" >/dev/null || true
          echo "[OK][already-applied] $rel_p -> ${target_dir#"$ROOT_DIR"/}"
        else
          reverse_candidates+=("$p")
        fi
      done
      if [[ ${#reverse_candidates[@]} -gt 0 ]]; then
        local rev_stage
        rev_stage="$(mktemp -d)"
        stage_touched_files "$target_dir" "$rev_stage" "${patches[@]}"
        local rev_ok=1
        for (( idx=${#patches[@]}-1; idx>=0; idx-- )); do
          p="${patches[$idx]}"
          rel_p="${p#"$ROOT_DIR"/}"
          if patch -d "$rev_stage" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
            patch -d "$rev_stage" -p1 -R -s --no-backup-if-mismatch < "$p" >/dev/null
          elif patch -d "$rev_stage" -p1 --forward --dry-run -s < "$p" >/dev/null 2>&1; then
            true
          else
            rev_ok=0
            break
          fi
        done
        rm -rf "$rev_stage"
        if [[ "$rev_ok" -eq 1 ]]; then
          for p in "${reverse_candidates[@]}"; do
            rel_p="${p#"$ROOT_DIR"/}"
            echo "[OK][already-applied] $rel_p -> ${target_dir#"$ROOT_DIR"/}"
          done
        else
          p="${reverse_candidates[0]}"
          rel_p="${p#"$ROOT_DIR"/}"
          echo "[FAIL] $rel_p does not apply cleanly to ${target_dir#"$ROOT_DIR"/}" >&2
          patch -d "$stage_dir" -p1 --forward --dry-run < "$p" || true
          rm -rf "$stage_dir"
          exit 1
        fi
      fi
      rm -rf "$stage_dir"
      ;;
    reverse)
      for (( idx=${#patches[@]}-1; idx>=0; idx-- )); do
        p="${patches[$idx]}"
        rel_p="${p#"$ROOT_DIR"/}"
        if patch -d "$target_dir" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
          patch -d "$target_dir" -p1 -R < "$p"
          echo "[REVERSED] $rel_p"
        else
          echo "[SKIP] $rel_p not currently applied"
        fi
      done
      ;;
    apply)
      for p in "${patches[@]}"; do
        rel_p="${p#"$ROOT_DIR"/}"
        if patch -d "$target_dir" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
          echo "[SKIP] $rel_p already applied"
        else
          patch -d "$target_dir" -p1 --forward < "$p"
          echo "[APPLIED] $rel_p"
        fi
      done
      ;;
  esac
}

apply_dir_patches "$ROOT_DIR/third_party/vllm-xpu-kernels" "$ROOT_DIR/patches/vllm-xpu-kernels"
apply_dir_patches "$ROOT_DIR/third_party/vllm" "$ROOT_DIR/patches/vllm"
