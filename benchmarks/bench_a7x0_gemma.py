#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the README's Gemma W4A16 streaming benchmark against an existing local server.

Use the same client for each build. Start the server with the README's fixed
model and engine settings. For a separate trace run, add the server options
--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/tmp/arc-traces
--profiler-config.torch_profiler_record_shapes=true and run this client with
--profile. Inspect worker traces with --trace-file FILE. Run timed measurements
on a server started without profiling.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from http.client import HTTPException
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen

PROMPT = (
    "Explain how a refrigerator moves heat from a cold compartment into a warmer room. "
    "Start with a one-sentence summary, then describe the compressor, condenser, "
    "expansion valve, and evaporator in that order. Write in plain English."
)


def post(url, payload):
    headers = {"Content-Type": "application/json"}
    if api_key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode(), headers=headers)
    return urlopen(request, timeout=300)


def read_stream(lines, started, clock=perf_counter):
    first = last = None
    usage = {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        message = json.loads(data)
        if "error" in message:
            raise ValueError(str(message["error"]))
        choices = message.get("choices") or []
        if choices and choices[0]["delta"].get("content"):
            last = clock()
            if first is None:
                first = last
        if message.get("usage"):
            usage = message["usage"]
    else:
        raise ValueError("Stream ended before [DONE]")
    tokens = usage.get("completion_tokens")
    if tokens != 64 or not isinstance(usage.get("prompt_tokens"), int):
        raise ValueError(f"Invalid usage: {usage!r}")
    if first is None or last <= first:
        raise ValueError("Missing timed content increments")
    return {"ttft_ms": (first - started) * 1000, "generation_tps": (tokens - 1) / (last - first),
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": tokens}


def run_round(base_url, model, concurrency):
    gate = Barrier(concurrency)
    payload = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
               "temperature": 0, "top_p": 1, "seed": 42, "max_tokens": 64,
               "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
               "stream": True, "stream_options": {"include_usage": True}}

    def request_one(index):
        gate.wait()
        start = perf_counter()
        try:
            with post(base_url + "/v1/chat/completions", payload) as stream:
                result = read_stream(stream, start)
        except (HTTPException, OSError, ValueError, KeyError, TypeError) as exc:
            result = {"error": str(exc)}
        return start, perf_counter(), {"request": index, **result}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples = list(pool.map(request_one, range(1, concurrency + 1)))
    duration = max(end for _, end, _ in samples) - min(start for start, _, _ in samples)
    requests = [sample for _, _, sample in samples]
    valid = all("error" not in sample for sample in requests)
    return {"requests": requests, "valid": valid,
            "total_output_tps": 64 * concurrency / duration if valid else None}


def benchmark(base_url, model, concurrencies=(1, 10)):
    results = []
    for concurrency in concurrencies:
        warmup = run_round(base_url, model, concurrency)
        rounds = [run_round(base_url, model, concurrency) for _ in range(3)]
        valid = warmup["valid"] and all(r["valid"] for r in rounds)
        samples = [req for r in rounds for req in r["requests"] if "error" not in req]
        summary = {}
        if samples:
            ttft = sorted(req["ttft_ms"] for req in samples)
            tps = [req["generation_tps"] for req in samples]
            summary = {"ttft_p50_ms": median(ttft), "ttft_p95_ms": ttft[ceil(.95 * len(ttft)) - 1],
                       "generation_tps_median": median(tps), "generation_tps_min": min(tps)}
        if valid:
            summary["total_output_tps_median"] = median(r["total_output_tps"] for r in rounds)
        results.append({"concurrency": concurrency, "valid": valid, "warmup": warmup,
                        "rounds": rounds, **summary})
    return results


def trace_routes(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    counts = Counter()
    device_times = defaultdict(list)
    cpu_calls = {}
    device_us_by_call = Counter()
    for event in events:
        name = event.get("name", "")
        args = event.get("args", {})
        external_id = args.get("External id")
        if event.get("cat") == "kernel" and "dur" in event:
            if external_id is not None:
                device_us_by_call[external_id] += event["dur"]
            if any(tag in name.lower() for tag in ("rmsnorm", "rms_norm", "gemv", "gemm")):
                device_times[name].append(event["dur"])
        shapes = args.get("Input Dims")
        if shapes is not None and (
            any(s in name.lower() for s in ("rms_norm", "rmsnorm", "gemv", "gemm", "layer_norm"))
            or name in {"aten::linear", "aten::matmul", "aten::mm", "aten::addmm"}
        ):
            key = (name, json.dumps(shapes))
            counts[key] += 1
            if external_id is not None:
                cpu_calls[external_id] = key
    times_by_shape = defaultdict(list)
    for external_id, duration in device_us_by_call.items():
        if external_id in cpu_calls:
            times_by_shape[cpu_calls[external_id]].append(duration)
    operators = []
    for key, count in counts.most_common():
        op, shapes = key
        row = {"operator": op, "input_shapes": json.loads(shapes), "calls": count}
        if key in times_by_shape:
            row["median_device_kernel_sum_us"] = median(times_by_shape[key])
            row["calls_with_device_time"] = len(times_by_shape[key])
        operators.append(row)
    return {
        "operators": operators,
        "device_kernels": [{"name": name, "calls": len(times), "median_us": median(times)}
                           for name, times in sorted(device_times.items())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="gemma-4-E4B-it")
    parser.add_argument("--concurrency", type=int, nargs="+", default=(1, 10),
                        help="Concurrent requests per round (default: 1 10).")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--profile", action="store_true", help="Trace one round at each concurrency.")
    modes.add_argument("--trace-file", type=Path, help="Summarize operator shapes in a worker trace.")
    args = parser.parse_args()
    if any(c < 1 for c in args.concurrency):
        parser.error("--concurrency requires positive integers")
    base = args.base_url.rstrip("/")
    if args.trace_file:
        routes = trace_routes(args.trace_file)
        print(json.dumps(routes, indent=2))
        return 0 if routes["operators"] else 1
    if args.profile:
        rounds = []
        for concurrency in args.concurrency:
            # A few engine steps capture both prefill and decode without recording
            # every kernel in all 64 output tokens.
            with post(base + "/start_profile", {"profile_prefix": f"gemma-c{concurrency}",
                                                 "max_iterations": 3}):
                pass
            try:
                rounds.append(run_round(base, args.model, concurrency))
            finally:
                with post(base + "/stop_profile", {}):
                    pass
        print(json.dumps({"model": args.model, "profiled_rounds_valid": [r["valid"] for r in rounds],
                          "errors": [req for r in rounds for req in r["requests"] if "error" in req]}))
        return 0 if all(r["valid"] for r in rounds) else 1
    results = benchmark(base, args.model, args.concurrency)
    print(json.dumps({"model": args.model, "results": results}, indent=2))
    return 0 if all(r["valid"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
