#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert Google's BF16 Gemma 4 E4B IT to symmetric W8A8 Compressed Tensors.

Point --source at the original checkpoint directory. Use --weights - to
stream its model.safetensors from stdin on a disk-constrained host. On Colab:

    colab run --gpu A100 --keep --timeout 7200 -s gemma-w8a8 \
        scripts/quantize_gemma_e4b_w8a8.py --from-hub --device cuda \
        --output /content/gemma-w8a8
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import torch


SOURCE_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
SOURCE_SHA256 = "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"
LINEAR_SHARD = "model-00001-of-00002.safetensors"
SHARED_SHARD = "model-00002-of-00002.safetensors"
ASSETS = ("chat_template.jinja", "generation_config.json", "processor_config.json",
          "tokenizer.json", "tokenizer_config.json")


def encode_header(header):
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data


def linear_weight(name, info):
    return (name.startswith("model.language_model.") and name.endswith(".weight")
            and len(info["shape"]) == 2
            and name not in {"model.language_model.embed_tokens.weight",
                             "model.language_model.embed_tokens_per_layer.weight"})


def quantize(data, shape, device):
    weight = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape).to(device).float()
    scale = weight.abs().amax(dim=1, keepdim=True) / 127
    if not torch.isfinite(scale).all().item():
        raise ValueError("Non-finite BF16 weights")
    scale.masked_fill_(scale == 0, 1.0)
    q = weight.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
    return q.cpu().numpy().tobytes(), scale.cpu().numpy().tobytes()


def convert(source, stream, output, device):
    digest = hashlib.sha256()

    def read(size):
        data = stream.read(size)
        if len(data) != size:
            raise EOFError("Truncated source model")
        digest.update(data)
        return data

    header_size, = struct.unpack("<Q", read(8))
    if not 0 < header_size < 16 * 1024**2:
        raise ValueError("Invalid safetensors header size")
    header = json.loads(read(header_size))
    header.pop("__metadata__", None)
    entries = sorted(header.items(), key=lambda e: e[1]["data_offsets"][0])
    headers = {shard: {"__metadata__": {"format": "pt"}} for shard in (LINEAR_SHARD, SHARED_SHARD)}
    sizes = {shard: 0 for shard in headers}
    index = {}
    ignore = ["lm_head"]

    def add(shard, name, dtype, shape, size):
        start = sizes[shard]
        sizes[shard] += size
        headers[shard][name] = dict(dtype=dtype, shape=shape, data_offsets=[start, start + size])
        index[name] = shard

    pos = 0
    for name, info in entries:
        start, end = info["data_offsets"]
        if start != pos or end < start:
            raise ValueError(f"Invalid source offsets for {name}")
        pos = end
        if linear_weight(name, info):
            n, k = info["shape"]
            if info["dtype"] != "BF16" or end - start != 2*n*k:
                raise ValueError(f"Expected BF16 linear weight: {name}")
            add(LINEAR_SHARD, name, "I8", [n, k], n*k)
            add(LINEAR_SHARD, name + "_scale", "F32", [n, 1], n*4)
        else:
            add(SHARED_SHARD, name, info["dtype"], info["shape"], end-start)
            if name.endswith(".weight"):
                ignore.append(name.removesuffix(".weight"))
    # The BF16 checkpoint includes K/V weights even for KV-sharing layers.
    if sum(linear_weight(n, v) for n, v in entries) != 379:
        raise ValueError("Unexpected Gemma E4B linear layer count")

    with ExitStack() as stack:
        files = {s: stack.enter_context((output / s).open("xb")) for s in headers}
        for shard, f in files.items():
            f.write(encode_header(headers[shard]))
        for name, info in entries:
            start, end = info["data_offsets"]
            remaining = end - start
            if linear_weight(name, info):
                weights, scales = quantize(read(remaining), info["shape"], device)
                files[LINEAR_SHARD].write(weights)
                files[LINEAR_SHARD].write(scales)
            else:
                while remaining:
                    chunk = read(min(remaining, 8 * 1024**2))
                    files[SHARED_SHARD].write(chunk)
                    remaining -= len(chunk)
    if stream.read(1) or digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Source SHA-256 mismatch; expected Google revision {SOURCE_REVISION}")

    config = json.loads((source / "config.json").read_text())
    common = dict(num_bits=8, type="int", symmetric=True)
    config["quantization_config"] = {
        "quant_method": "compressed-tensors", "quantization_status": "compressed",
        "format": "int-quantized", "ignore": ignore, "config_groups": {"group_0": {
            "targets": ["Linear"], "format": "int-quantized",
            "weights": dict(common, strategy="channel", dynamic=False),
            "input_activations": dict(common, strategy="token", dynamic=True),
        }},
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in ASSETS:
        shutil.copyfile(source / name, output / name)
    (output / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(sizes.values())}, "weight_map": index,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source", type=Path)
    source_group.add_argument("--from-hub", action="store_true",
                              help="Download the pinned official BF16 checkpoint.")
    parser.add_argument("--weights", help="Override source/model.safetensors; '-' reads stdin.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.from_hub and args.weights:
        parser.error("--weights requires --source")
    if args.device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        print(f"Quantizing on {gpu.name} ({gpu.total_memory / 2**30:.1f} GiB)", flush=True)
    source = args.source
    if args.from_hub:
        from huggingface_hub import snapshot_download
        source = Path(snapshot_download("google/gemma-4-E4B-it", revision=SOURCE_REVISION,
                                       token=False, allow_patterns=["model.safetensors", "config.json", *ASSETS]))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp, ExitStack() as stack:
        stream = sys.stdin.buffer if args.weights == "-" else stack.enter_context(
            Path(args.weights or source / "model.safetensors").open("rb"))
        staging = Path(temp) / "model"
        staging.mkdir()
        convert(source, stream, staging, args.device)
        manifest = []
        for name in (LINEAR_SHARD, SHARED_SHARD):
            with (staging / name).open("rb") as shard:
                digest = hashlib.file_digest(shard, "sha256").hexdigest()
            manifest.append(f"{digest}  {name}\n")
        (staging / "SHA256SUMS").write_text("".join(manifest))
        staging.rename(args.output)
        print("".join(manifest), end="", flush=True)


if __name__ == "__main__":
    main()
