#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 MODEL-Q8_0.gguf [MTP-Q8_0.gguf]" >&2
    exit 2
fi
for model in "$@"; do
    if [[ ! -r "$model" ]]; then
        echo "Cannot read GGUF: $model" >&2
        exit 1
    fi
done

server=${LLAMA_SERVER:-llama-server}
device=${LLAMA_ARG_DEVICE:-}
if [[ -z "$device" ]]; then
    devices=$("$server" --list-devices)
    device=$(awk '/Vulkan[0-9]+:.*Arc.*A7[57]0/ {sub(/:$/, "", $1); print $1; exit}' <<< "$devices")
    if [[ -z "$device" ]]; then
        echo "Cannot find an Arc A750/A770 Vulkan device in the llama-server device list." >&2
        exit 1
    fi
fi

draft=()
if (( $# == 2 )); then
    draft=(--spec-type draft-mtp --spec-draft-model "$2" --spec-draft-n-max 3)
fi
exec "$server" --model "$1" --alias gemma-4-E4B-it --device "$device" \
    --gpu-layers all --fit off --override-tensor '^per_layer_token_embd\.weight$=CPU' \
    --flash-attn on --ctx-size 32768 --parallel 1 --batch-size 512 --ubatch-size 128 \
    --reasoning off --no-cache-prompt --host "${LLAMA_ARG_HOST:-127.0.0.1}" \
    --port "${LLAMA_ARG_PORT:-8000}" "${draft[@]}"
