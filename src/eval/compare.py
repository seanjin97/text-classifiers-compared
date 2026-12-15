"""Paired clustered bootstrap of differences between two systems.

    python3 -m src.eval.compare SYSTEM_A SYSTEM_B [--gold data/test_*.jsonl] [--pred-dir results/predictions]
Reports A - B for exact match and strict event F1 with 95% CI and the share of resamples with A > B.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from src.eval import score as S


def compare(gold, pa, pb, n_boot=S.N_BOOT, seed=0):
    Ma = S.stat_matrix([S.message_stats(r, pa.get(r["id"])) for r in gold])
    Mb = S.stat_matrix([S.message_stats(r, pb.get(r["id"])) for r in gold])
    cids = S.cluster_ids(gold)
    Ca, Cb = S.cluster_sums(Ma, cids), S.cluster_sums(Mb, cids)
    draws = S.bootstrap_draws(len(Ca), n_boot, seed)  # same resamples for both systems
    out = {}
    pt_a, pt_b = S.metrics_from_sums(Ca.sum(0)), S.metrics_from_sums(Cb.sum(0))
    for k in ("exact_match", "strict_f1"):
        diffs = np.array([S.metrics_from_sums(Ca[d].sum(0))[k] - S.metrics_from_sums(Cb[d].sum(0))[k] for d in draws])
        out[k] = {"a": float(pt_a[k]), "b": float(pt_b[k]), "diff": float(pt_a[k] - pt_b[k]),
                  "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                  "p_a_better": float((diffs > 0).mean())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--gold", nargs="+", default=["data/test_*.jsonl"])
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--out-dir", default="results/metrics")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    x = ap.parse_args(argv)
    gold = S.load_gold(x.gold)
    res = compare(gold, S.load_pred(os.path.join(x.pred_dir, x.a + ".jsonl")),
                  S.load_pred(os.path.join(x.pred_dir, x.b + ".jsonl")), x.n_boot)
    res.update({"system_a": x.a, "system_b": x.b, "n_messages": len(gold)})
    os.makedirs(x.out_dir, exist_ok=True)
    with open(os.path.join(x.out_dir, f"compare_{x.a}_vs_{x.b}.json"), "w") as f:
        json.dump(res, f, indent=2)
    for k in ("exact_match", "strict_f1"):
        r = res[k]
        print(f"{k}: {x.a}={r['a']:.4f} {x.b}={r['b']:.4f} diff={r['diff']:+.4f} CI95=[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
