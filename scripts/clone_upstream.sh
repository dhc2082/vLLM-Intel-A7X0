#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_FILE="$ROOT_DIR/UPSTREAM_VERSIONS.lock"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--force] [component ...]

Shallow-clones pinned upstream repositories from UPSTREAM_VERSIONS.lock into
third_party/ and strips nested .git directories for Monorepo tracking.

Components: vllm, vllm_xpu_kernels, onednn, sycl_tla, llm_scaler
Options:
  --force    Remove and re-clone existing target directories
  -h, --help Show this help
EOF
}

FORCE=0
REQUESTED=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      REQUESTED+=("$1")
      shift
      ;;
  esac
done

export LOCK_FILE
PARSED_ROWS="$(
  python3 - <<'PY'
import os
import tomllib

with open(os.environ["LOCK_FILE"], "rb") as f:
    data = tomllib.load(f)

for name, item in data.get("upstreams", {}).items():
    print(f"{name}|{item['repo']}|{item['ref']}|{item['commit']}|{item['target']}")
PY
)"

clone_one() {
  local name="$1"
  local repo="$2"
  local ref="$3"
  local commit="$4"
  local rel_target="$5"
  local dest="$ROOT_DIR/$rel_target"

  if [[ -d "$dest" ]] && [[ -n "$(ls -A "$dest" 2>/dev/null)" ]]; then
    if [[ "$FORCE" -eq 1 ]]; then
      echo "[clone_upstream] Removing existing $rel_target (--force)"
      rm -rf "$dest"
    else
      echo "[clone_upstream] Skipping $name ($rel_target already populated)"
      return 0
    fi
  fi

  echo "[clone_upstream] Fetching $name from $repo @ $commit ($ref) -> $rel_target"
  rm -rf "$dest"
  mkdir -p "$dest"
  git init -q "$dest"
  git -C "$dest" remote add origin "$repo"
  git -C "$dest" fetch --depth 1 origin "$commit"
  git -C "$dest" checkout -q FETCH_HEAD

  local actual_commit
  actual_commit="$(git -C "$dest" rev-parse HEAD)"
  if [[ "$actual_commit" != "$commit" ]]; then
    echo "[clone_upstream] ERROR: $name checked out $actual_commit != expected $commit" >&2
    exit 1
  fi

  # Strip nested .git so files are tracked directly in the Monorepo.
  rm -rf "$dest/.git"
  printf "%s\n" "$actual_commit" > "$dest/.UPSTREAM_COMMIT"
  printf "%s\n" "$ref" > "$dest/.UPSTREAM_REF"
  echo "[clone_upstream] Ready: $rel_target ($actual_commit)"
}

while IFS='|' read -r name repo ref commit target; do
  [[ -z "$name" ]] && continue
  if [[ ${#REQUESTED[@]} -gt 0 ]]; then
    matched=0
    for r in "${REQUESTED[@]}"; do
      if [[ "$r" == "$name" ]]; then
        matched=1
        break
      fi
    done
    [[ "$matched" -eq 1 ]] || continue
  fi
  clone_one "$name" "$repo" "$ref" "$commit" "$target"
done <<< "$PARSED_ROWS"
