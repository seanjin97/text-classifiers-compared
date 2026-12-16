"""Confidence cascade (ADR 0008): student answers, the least-confident messages go to Sonnet.

    python3 -m src.distill.cascade --system distil_mt5 \
        --gold data/test_*.jsonl --pred results/predictions/distil_mt5.jsonl \
        --dev-gold data/dev.jsonl data/distill/transfer_dev_teacher.jsonl --dev-pred results/predictions/distil_mt5_dev.jsonl \
        [--sonnet results/predictions/sonnet55_zeroshot.jsonl]

Route rates 0,5,10,15,20,30,40,50,100 %: lowest `confidence` first; invalid student outputs are always
routed (so a route rate below the invalid share still routes all invalid ones).  A routed message takes the
Sonnet prediction.  Reported per rate: exact match, strict event F1, false-event rate (all via
src.eval.score), and the realised Sonnet-call share.  Operating point: the confidence cutoff that routes
20% of the dev predictions (invalid + lowest confidence), applied to test; the realised test route rate is
reported.  Outputs: results/distill/cascade_<system>.json and results/distill/confidence_<system>.jsonl
(id, split, confidence, routed at the operating point; dev and test rows).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, ".")
from src.eval.score import aggregate, load_gold, load_pred, message_stats  # noqa: E402

RATES = (0, 5, 10, 15, 20, 30, 40, 50, 100)


def _valid(p, text) -> bool:
    from src.eval.score import parse_pred
    return parse_pred(p, text) is not None


def route_order(gold, pred):
    """Indices sorted so invalid come first, then ascending confidence."""
    def key(i):
        p = pred.get(gold[i]["id"])
        ok = p is not None and _valid(p, gold[i]["text"])
        c = p.get("confidence") if p else None
        return (ok, c if c is not None and not (isinstance(c, float) and math.isnan(c)) else -math.inf, i)
    return sorted(range(len(gold)), key=key)


def score_mix(gold, student, sonnet, routed: set[int]):
    stats = []
    for i, r in enumerate(gold):
        p = sonnet.get(r["id"]) if i in routed else student.get(r["id"])
        stats.append(message_stats(r, p))
    a = aggregate(stats, None)
    return {"exact_match": a["exact_match"], "strict_f1": a["event_strict"]["f1"],
            "false_event_rate": a["false_event_rate"], "invalid_rate": a["invalid_rate"]}


def cutoff_for_rate(gold, pred, rate):
    """Confidence cutoff t such that {invalid} U {valid with conf < t} is ~rate of messages."""
    order = route_order(gold, pred)
    n_target = round(rate * len(gold))
    n_inv = sum(1 for i in order if not _valid(pred.get(gold[i]["id"]), gold[i]["text"]))
    k = n_target - n_inv
    valid = [pred[gold[i]["id"]]["confidence"] for i in order[n_inv:]]  # ascending
    if k <= 0 or not valid:
        return -math.inf
    return valid[min(k, len(valid) - 1)] if k < len(valid) else math.inf


def is_routed(rec, p, cutoff):
    return p is None or not _valid(p, rec["text"]) or p.get("confidence") is None or p["confidence"] < cutoff


def run(system, gold_paths, pred_path, sonnet_path, dev_gold_paths, dev_pred_path, out_dir="results/distill", dev_rate=0.2):
    gold, student, sonnet = load_gold(gold_paths), load_pred(pred_path), load_pred(sonnet_path)
    order = route_order(gold, student)
    n_inv = sum(1 for r in gold if not _valid(student.get(r["id"]), r["text"]))
    rows = []
    for pct in RATES:
        n_route = max(round(pct / 100 * len(gold)), n_inv if pct < 100 else len(gold))
        routed = set(order[:n_route])
        rows.append({"route_rate_target": pct / 100, "route_rate": len(routed) / len(gold),
                     "sonnet_call_share": len(routed) / len(gold), **score_mix(gold, student, sonnet, routed)})
    res = {"system": system, "n_test": len(gold), "n_student_invalid_test": n_inv, "curve": rows}
    dev_gold = load_gold(dev_gold_paths)
    dev_pred = load_pred(dev_pred_path)
    cut = cutoff_for_rate(dev_gold, dev_pred, dev_rate)
    routed = {i for i, r in enumerate(gold) if is_routed(r, student.get(r["id"]), cut)}
    dev_routed = {i for i, r in enumerate(dev_gold) if is_routed(r, dev_pred.get(r["id"]), cut)}
    res["operating_point"] = {
        "dev_target_route_rate": dev_rate, "dev_confidence_cutoff": None if math.isinf(cut) else cut,
        "dev_cutoff_raw": str(cut), "dev_realised_route_rate": len(dev_routed) / len(dev_gold),
        "test_realised_route_rate": len(routed) / len(gold), **score_mix(gold, student, sonnet, routed)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"cascade_{system}.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(out_dir, f"confidence_{system}.jsonl"), "w", encoding="utf-8") as f:
        for split, recs, pr, rt in (("dev", dev_gold, dev_pred, dev_routed), ("test", gold, student, routed)):
            for i, r in enumerate(recs):
                p = pr.get(r["id"]) or {}
                f.write(json.dumps({"id": r["id"], "split": split, "confidence": p.get("confidence"),
                                    "valid": bool(p) and _valid(p, r["text"]), "routed": i in rt,
                                    "cutoff": res["operating_point"]["dev_confidence_cutoff"]}) + "\n")
    print_table(res)
    return res


def print_table(res):
    print(f"\n### Cascade: {res['system']} (test n={res['n_test']}, student-invalid={res['n_student_invalid_test']})\n")
    print("| route rate | Sonnet-call share | exact | strict F1 | FER |\n|---|---|---|---|---|")
    for r in res["curve"]:
        print(f"| {r['route_rate_target']*100:.0f}% | {r['sonnet_call_share']*100:.1f}% | {r['exact_match']:.3f} | "
              f"{r['strict_f1']:.3f} | {r['false_event_rate']:.3f} |")
    o = res["operating_point"]
    print(f"\nOperating point (dev cutoff {o['dev_cutoff_raw']} for {o['dev_target_route_rate']*100:.0f}% dev routing): "
          f"test route rate {o['test_realised_route_rate']*100:.1f}%, exact {o['exact_match']:.3f}, "
          f"strict F1 {o['strict_f1']:.3f}, FER {o['false_event_rate']:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--gold", nargs="+", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--sonnet", default="results/predictions/sonnet55_zeroshot.jsonl")
    ap.add_argument("--dev-gold", nargs="+", required=True)
    ap.add_argument("--dev-pred", required=True)
    ap.add_argument("--out-dir", default="results/distill")
    a = ap.parse_args(argv)
    run(a.system, a.gold, a.pred, a.sonnet, a.dev_gold, a.dev_pred, a.out_dir)


if __name__ == "__main__":
    main()
