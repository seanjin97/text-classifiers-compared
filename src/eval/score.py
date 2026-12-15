"""Shared scorer (ADR 0007).  Scores any system's prediction JSONL against gold.

    python3 -m src.eval.score --gold data/test_*.jsonl --pred results/predictions/X.jsonl --out results/metrics/X.json

Prediction line: {"id":..., "events":[{"label":..., "location":[s,e]|null}], "valid": true|false}
Design notes
  * invalid (valid=false, missing, unknown label, malformed/out-of-range span): message is wrong, all gold
    events are FN, no predicted events are counted (never an empty prediction).
  * false-event rate counts an invalid prediction on a gold-empty message as a failure; the
    `false_event_rate_valid_only` field excludes invalid ones.
  * macro F1 averages over labels with gold support > 0.
  * `no_show_recall` is label-only recall; `no_show_recall_strict` needs the span too.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np

LABELS = ("PICKED_UP", "DROPPED_OFF", "NOT_PICKED_UP_NO_SHOW", "MISSING_NOT_FOUND", "RETURNED_CANCELLED")
DECOY_PHENOMENA = ("request_decoy", "plan_decoy", "question_decoy", "conditional_decoy", "negation_decoy",
                   "failed_delivery_decoy", "habitual_decoy", "chitchat")
NS = "NOT_PICKED_UP_NO_SHOW"
N_BOOT = 1000


# ------------------------------------------------------------------ io
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold(patterns):
    rows = []
    for p in patterns:
        for f in sorted(glob.glob(p)) or [p]:
            rows += read_jsonl(f)
    return rows


def load_pred(path):
    return {r["id"]: r for r in read_jsonl(path)}


# ------------------------------------------------------------------ per-message
def _key(ev):
    loc = ev.get("location")
    return (ev["label"], tuple(loc) if loc is not None else None)


def gold_events(rec):
    return [_key(e) for e in rec["events"]]


def parse_pred(pred, text):
    """Return list of (label, span|None) or None if the prediction is invalid."""
    if pred is None or pred.get("valid") is not True:
        return None
    evs = pred.get("events")
    if not isinstance(evs, list):
        return None
    out = []
    for e in evs:
        if not isinstance(e, dict) or e.get("label") not in LABELS:
            return None
        loc = e.get("location")
        if loc is not None:
            if (not isinstance(loc, (list, tuple)) or len(loc) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in loc)
                    or not (0 <= loc[0] < loc[1] <= len(text))):
                return None
            loc = tuple(loc)
        out.append((e["label"], loc))
    return out


def inter(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


def _tok_f1(a: str, b: str) -> float:
    ca, cb = Counter(a.split()), Counter(b.split())
    ov = sum((ca & cb).values())
    if ov == 0:
        return 0.0
    p, r = ov / sum(cb.values()), ov / sum(ca.values())
    return 2 * p * r / (p + r)


def lenient_matches(text, gold, pred) -> int:
    """Greedy one-to-one matching: same label and (both null or token-overlap F1 >= 0.5)."""
    cands = []
    for gi, (gl, gs) in enumerate(gold):
        for pi, (pl, ps) in enumerate(pred):
            if gl != pl:
                continue
            if gs is None and ps is None:
                sc = 2.0
            elif gs is None or ps is None:
                continue
            else:
                sc = 1.5 if gs == ps else _tok_f1(text[gs[0]:gs[1]], text[ps[0]:ps[1]])
                if sc < 0.5:
                    continue
            cands.append((-sc, gi, pi))
    cands.sort()
    ug, up, n = set(), set(), 0
    for _, gi, pi in cands:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi); n += 1
    return n


def message_stats(rec, pred):
    """All sufficient statistics for one message."""
    text = rec["text"]
    g = gold_events(rec)
    p = parse_pred(pred, text)
    valid = p is not None
    p = p if valid else []
    gc, pc = Counter(g), Counter(p)
    st = {
        "id": rec["id"], "valid": valid, "gold_n": len(g), "pred_n": len(p),
        "exact": valid and gc == pc,
        "strict_tp": inter(gc, pc),
        "lenient_tp": lenient_matches(text, g, p) if valid else 0,
        "label_tp": {}, "label_g": {}, "label_p": {}, "strict_tp_l": {},
        "span_g": len([x for x in g if x[1] is not None]), "span_p": len([x for x in p if x[1] is not None]),
        "span_tp": inter(Counter(x[1] for x in g if x[1] is not None), Counter(x[1] for x in p if x[1] is not None)),
        "gold_empty": len(g) == 0, "fe": len(g) == 0 and valid and len(p) > 0, "fe_inv": len(g) == 0 and not valid,
    }
    gl, pl = Counter(x[0] for x in g), Counter(x[0] for x in p)
    for l in LABELS:
        st["label_g"][l], st["label_p"][l] = gl[l], pl[l]
        st["label_tp"][l] = min(gl[l], pl[l])
        st["strict_tp_l"][l] = inter(Counter(x for x in g if x[0] == l), Counter(x for x in p if x[0] == l))
    return st


# ------------------------------------------------------------------ aggregation
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def aggregate(stats, tpk):
    """Aggregate message stats into overall metrics. tpk: 'strict_tp_l' or 'label_tp' per-label key."""
    n = len(stats)
    G = sum(s["gold_n"] for s in stats)
    P = sum(s["pred_n"] for s in stats)
    out = {"n_messages": n, "n_gold_events": G, "n_pred_events": P}
    out["exact_match"] = float(np.mean([s["exact"] for s in stats])) if n else float("nan")
    bearing = [s for s in stats if s["gold_n"] > 0]
    out["exact_match_event_bearing"] = float(np.mean([s["exact"] for s in bearing])) if bearing else float("nan")
    out["n_event_bearing"] = len(bearing)
    for name, key in (("strict", "strict_tp"), ("lenient", "lenient_tp"), ("label_only", None)):
        tp = sum((s[key] if key else sum(s["label_tp"].values())) for s in stats)
        out[f"event_{name}"] = prf(tp, P - tp, G - tp)
    for name, key in (("strict", "strict_tp_l"), ("label_only", "label_tp")):
        per = {}
        for l in LABELS:
            tp = sum(s[key][l] for s in stats)
            gl = sum(s["label_g"][l] for s in stats)
            pl = sum(s["label_p"][l] for s in stats)
            d = prf(tp, pl - tp, gl - tp)
            d["support"] = gl
            per[l] = d
        out[f"per_label_{name}"] = per
        sup = [l for l in LABELS if per[l]["support"] > 0]
        out[f"macro_f1_{name}"] = float(np.mean([per[l]["f1"] for l in sup])) if sup else float("nan")
        out[f"micro_f1_{name}"] = out["event_strict" if name == "strict" else "event_label_only"]["f1"]
    sg, sp, st_ = sum(s["span_g"] for s in stats), sum(s["span_p"] for s in stats), sum(s["span_tp"] for s in stats)
    out["location_span"] = prf(st_, sp - st_, sg - st_)
    empt = [s for s in stats if s["gold_empty"]]
    out["n_gold_empty"] = len(empt)
    out["false_event_rate"] = (sum(s["fe"] or s["fe_inv"] for s in empt) / len(empt)) if empt else float("nan")
    ve = [s for s in empt if s["valid"]]
    out["false_event_rate_valid_only"] = (sum(s["fe"] for s in ve) / len(ve)) if ve else float("nan")
    out["no_show_recall"] = out["per_label_label_only"][NS]["recall"]
    out["no_show_recall_strict"] = out["per_label_strict"][NS]["recall"]
    out["invalid_rate"] = (sum(not s["valid"] for s in stats) / n) if n else float("nan")
    return out


# ------------------------------------------------------------------ bootstrap
def cluster_ids(recs):
    return [r["meta"].get("template_id") if r["meta"].get("source") == "programmatic" else r["id"] for r in recs]


def stat_matrix(stats):
    """Per-message vector: n, exact, strict_tp, gold, pred, gold_empty, fe, then (label_tp, gold, pred) per label."""
    rows = []
    for s in stats:
        v = [1, s["exact"], s["strict_tp"], s["gold_n"], s["pred_n"], s["gold_empty"], s["fe"] or s["fe_inv"]]
        for l in LABELS:
            v += [s["label_tp"][l], s["label_g"][l], s["label_p"][l]]
        rows.append(v)
    return np.array(rows, dtype=float)


def metrics_from_sums(v):
    n, ex, tp, g, p, ge, fe = v[:7]
    f1 = 2 * tp / (g + p) if g + p else 0.0
    fs = []
    for i in range(len(LABELS)):
        ltp, lg, lp = v[7 + 3 * i: 10 + 3 * i]
        if lg > 0:
            fs.append(2 * ltp / (lg + lp) if lg + lp else 0.0)
    return {"exact_match": ex / n if n else np.nan, "strict_f1": f1,
            "label_only_macro_f1": float(np.mean(fs)) if fs else np.nan,
            "false_event_rate": fe / ge if ge else np.nan}


def cluster_sums(M, cids):
    uniq = sorted(set(cids))
    idx = {c: i for i, c in enumerate(uniq)}
    C = np.zeros((len(uniq), M.shape[1]))
    for row, c in zip(M, cids):
        C[idx[c]] += row
    return C


def bootstrap_draws(n_clusters, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_boot, n_clusters))


def bootstrap_ci(C, draws):
    res = {k: [] for k in ("exact_match", "strict_f1", "label_only_macro_f1", "false_event_rate")}
    for d in draws:
        m = metrics_from_sums(C[d].sum(axis=0))
        for k in res:
            res[k].append(m[k])
    out = {}
    for k, v in res.items():
        v = np.array(v, dtype=float)
        if np.isnan(v).all():
            out[k] = {"lo": None, "hi": None}
        else:
            out[k] = {"lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5))}
    return out


# ------------------------------------------------------------------ driver
def evaluate(gold, preds, n_boot=N_BOOT, seed=0):
    stats = [message_stats(r, preds.get(r["id"])) for r in gold]
    out = aggregate(stats, None)
    out["n_missing_predictions"] = sum(r["id"] not in preds for r in gold)
    slices = {}
    keys = {"source:" + r["meta"]["source"] for r in gold}
    for r in gold:
        keys |= {"phenomenon:" + p for p in r["meta"].get("phenomena", [])}
    for k in sorted(keys):
        kind, val = k.split(":", 1)
        sel = [s for s, r in zip(stats, gold)
               if (r["meta"]["source"] == val if kind == "source" else val in r["meta"].get("phenomena", []))]
        a = aggregate(sel, None)
        slices[k] = {"n": len(sel), "exact_match": a["exact_match"], "strict_f1": a["event_strict"]["f1"],
                     "invalid_rate": a["invalid_rate"]}
    out["slices"] = slices
    fer = {}
    for ph in DECOY_PHENOMENA:
        sel = [s for s, r in zip(stats, gold) if s["gold_empty"] and ph in r["meta"].get("phenomena", [])]
        fer[ph] = {"n": len(sel), "false_event_rate": (sum(s["fe"] or s["fe_inv"] for s in sel) / len(sel)) if sel else None}
    out["false_event_rate_by_decoy"] = fer
    M = stat_matrix(stats)
    C = cluster_sums(M, cluster_ids(gold))
    out["bootstrap"] = {"n_resamples": n_boot, "n_clusters": len(C), "seed": seed,
                        "ci95": bootstrap_ci(C, bootstrap_draws(len(C), n_boot, seed))}
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", nargs="+", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    gold, preds = load_gold(a.gold), load_pred(a.pred)
    res = evaluate(gold, preds, a.n_boot)
    res["system"] = os.path.splitext(os.path.basename(a.pred))[0]
    res = _clean(res)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    ci = res["bootstrap"]["ci95"]
    print(f"{res['system']}: n={res['n_messages']} exact={res['exact_match']:.3f} "
          f"strictF1={res['event_strict']['f1']:.3f} labelF1={res['event_label_only']['f1']:.3f} "
          f"FER={res['false_event_rate']} invalid={res['invalid_rate']:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
