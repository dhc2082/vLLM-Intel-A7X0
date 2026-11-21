#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: $0 BACKUP_DIRECTORY USER@A750 [SSH_OPTIONS...]" >&2
    exit 2
fi
backup=$1
destination=$2
shift 2
shard=model-00002-of-00002.safetensors
test -r "$backup/$shard.zst"
remote_setup='
    set -eu
    umask 077
    shared=/tmp/gemma-4-e4b-w8a8-shared
    model=/opt/vllm-models/gemma-4-E4B-it-W8A8
    shard=model-00002-of-00002.safetensors
    expected=$(grep -F "  $shard" "$model/SHA256SUMS" | cut -d" " -f1)
    test "${#expected}" -eq 64
    verify() { printf "%s  %s\n" "$expected" "$1" | sha256sum --check --status; }
'
state=$(ssh "$@" "$destination" "$remote_setup"'
    if test -f "$shared/$shard" && verify "$shared/$shard"; then echo ready; else echo restore; fi
')
if [[ $state == ready ]]; then
    exit 0
fi
zstd -dc -- "$backup/$shard.zst" | ssh "$@" "$destination" "$remote_setup"'
    mkdir -p "$shared"
    tmp=$(mktemp "$shared/.shared.XXXXXXXX")
    cleanup() { rm -f -- "$tmp"; }
    trap cleanup EXIT
    cat > "$tmp"
    verify "$tmp"
    mv -fT "$tmp" "$shared/$shard"
'
