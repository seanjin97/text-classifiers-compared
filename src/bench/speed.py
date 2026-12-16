"""Local speed harness (ADR 0007).

    python3 -m src.bench.speed --system rules|tfidf_crf --test data/test_*.jsonl [--model-dir models/tfidf_crf]
Writes results/speed/<system>.json: training time, batch-1 latency p50/p95/p99 (ms) over all test
messages after 50 warm-up calls, batched throughput (msgs/s, whole set in one call), CPU seconds per
1k messages, model size on disk, CPU info.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import time

import numpy as np

from src.classical.common import read_many

SYSTEMS = {"rules": "src.classical.rules", "tfidf_crf": "src.classical.tfidf_crf"}
WARMUP = 50


def module_for(system):
    """Systems not listed explicitly map by name: *mt5* -> seq2seq student, distil_tfidf* -> tfidf_crf."""
    if system in SYSTEMS:
        return SYSTEMS[system]
    if "mt5" in system:
        return "src.distill.mt5_student"
    if system.startswith("distil_tfidf"):
        return "src.classical.tfidf_crf"
    raise SystemExit(f"unknown system {system}")


def cpu_info():
    model = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"nproc": os.cpu_count(), "model_name": model}


def size_on_disk(paths):
    total = 0
    for p in paths:
        if os.path.isdir(p):
            for r, _, fs in os.walk(p):
                total += sum(os.path.getsize(os.path.join(r, f)) for f in fs)
        elif os.path.exists(p):
            total += os.path.getsize(p)
    return total


def measure(predictor, texts, warmup=WARMUP, latency_n=None):
    """Batch-1 latency over the first `latency_n` texts (default all) after `warmup` calls; batched throughput
    over all texts in one predict_batch call."""
    for i in range(warmup):
        predictor.predict(texts[i % len(texts)])
    lat = []
    lat_texts = texts if latency_n is None else texts[:latency_n]
    for t in lat_texts:
        t0 = time.perf_counter()
        predictor.predict(t)
        lat.append((time.perf_counter() - t0) * 1000)
    c0, t0 = time.process_time(), time.perf_counter()
    predictor.predict_batch(texts)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    return {
        "n_messages": len(texts), "n_latency_messages": len(lat_texts), "warmup_calls": warmup,
        "latency_batch1_ms": {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(np.mean(lat))},
        "throughput_batched_msgs_per_s": len(texts) / wall, "batched_wall_seconds": wall,
        "cpu_seconds_per_1k_messages": cpu / len(texts) * 1000,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--latency-n", type=int, default=None, help="messages for batch-1 latency (default: all)")
    ap.add_argument("--batch-size", type=int, default=32, help="mt5 batched-throughput batch size")
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out-dir", default="results/speed")
    a = ap.parse_args(argv)
    mod = importlib.import_module(module_for(a.system))
    model_dir = a.model_dir or f"models/{a.system}"
    pred = mod.Predictor(model_dir, a.batch_size) if "mt5" in a.system else mod.Predictor(model_dir)
    texts = [r["text"] for r in read_many(a.test)]
    res = {"system": a.system, **measure(pred, texts, latency_n=a.latency_n)}
    log = os.path.join(model_dir, "train_log.json")
    res["training_seconds"] = json.load(open(log))["training_seconds"] if os.path.exists(log) else 0.0
    res["model_size_bytes"] = size_on_disk(pred.model_paths())
    res["cpu"] = cpu_info()
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"{a.system}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    l = res["latency_batch1_ms"]
    print(f"{a.system}: p50={l['p50']:.2f}ms p95={l['p95']:.2f}ms p99={l['p99']:.2f}ms "
          f"throughput={res['throughput_batched_msgs_per_s']:.0f} msg/s size={res['model_size_bytes']}B -> {out}")


if __name__ == "__main__":
    main()
