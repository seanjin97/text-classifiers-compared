"""Replay the label-set comparison from the repository root."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

HERE = Path(__file__).resolve().parents[2] / "results/raw/qwen"
LABELS = ["PICKED_UP", "DROPPED_OFF", "NOT_PICKED_UP_NO_SHOW",
          "MISSING_NOT_FOUND", "RETURNED_CANCELLED"]
SPLITS = ["dev", "test_programmatic", "test_llm_natural", "test_llm_hard"]


def read(path):
    with open(path, encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def labels(row):
    # Extra column for invalid predictions so they never match an empty target.
    if not row.get("valid", True):
        return [False] * 5 + [True]
    found = {e["label"] for e in row["events"]}
    if found.difference(LABELS):
        raise ValueError(found)
    return [name in found for name in LABELS] + [False]


def align(rows, ids):
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(ids):
        raise ValueError("Missing, duplicate or unexpected predictions")
    return np.array([labels(by_id[uid]) for uid in ids])


def metrics(y, p):
    exact = (y == p).all(axis=1)
    positive = y.any(axis=1)
    return {
        "exact": float(exact.mean()),
        "positive_exact": float(exact[positive].mean()),
        "multi_exact": float(exact[y.sum(axis=1) > 1].mean()),
        "micro_f1": float(f1_score(y, p, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y[:, :5], p[:, :5], average="macro", zero_division=0)),
        "false_event": float(p[~positive, :5].any(axis=1).mean()),
        "invalid": int(p[:, 5].sum()),
        "per_label_f1": dict(zip(LABELS, f1_score(y[:, :5], p[:, :5],
                                                   average=None, zero_division=0).tolist()))
    }


def fit(x, y, test):
    head = OneVsRestClassifier(LogisticRegression(max_iter=1000)).fit(x, y[:, :5])
    return np.column_stack([head.predict(test).astype(bool), np.zeros(test.shape[0], bool)])


def paired(rows, y, a, b):
    # Resample whole template or contrast groups. Natural examples are independent.
    groups = {}
    for i, row in enumerate(rows):
        name = row["meta"]["source"]
        unit = row["id"] if name == "llm_natural" else row["meta"]["template_id"]
        groups.setdefault((name, unit), []).append(i)
    delta = (a == y).all(axis=1).astype(int) - (b == y).all(axis=1).astype(int)
    totals = np.array([[delta[ix].sum(), len(ix)] for ix in groups.values()])
    draws = np.random.default_rng(0).integers(len(groups), size=(1000, len(groups)))
    wins, n = totals[draws].sum(axis=1).T
    return {"points": float(delta.mean()*100), "groups": len(groups),
            "ci95": np.percentile(100*wins/n, [2.5, 97.5]).tolist()}


def main():
    parts = [read(f"data/{s}.jsonl") for s in SPLITS]
    if list(map(len, parts)) != [500, 1000, 500, 500]:
        raise ValueError("Unexpected split sizes")
    dev, rows = parts[0], sum(parts[1:], [])
    ids = [r["id"] for r in dev + rows]
    raw = read(HERE / "logits.ndjson")
    if len(ids) != len(set(ids)) or [r[0] for r in raw] != ids:
        raise ValueError("Logits must match the split IDs in order")
    scores = np.array([r[1] for r in raw])
    if scores.shape != (len(ids), 6) or not np.isfinite(scores).all() or (np.ptp(scores, axis=1) == 0).any():
        raise ValueError("Invalid label scores")
    n = len(dev)
    train = np.array([labels(r) for r in dev])
    # Scores relative to N (none) cancel the shared logit offset.
    features = scores[:, :5] - scores[:, 5:]
    predicted = {"qwen_top1": np.eye(6, dtype=bool)[scores[n:].argmax(axis=1)]}
    predicted["qwen_top1"][:, 5] = False
    predicted["qwen_head"] = fit(features[:n], train, features[n:])
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)
    x = vec.fit_transform(r["text"] for r in dev)
    predicted["char_lr_500"] = fit(x, train, vec.transform(r["text"] for r in rows))
    for system in ["rules", "tfidf_crf", "gpt6_luna_codex", "sonnet55_zeroshot"]:
        predicted[system] = align(read(f"results/predictions/{system}.jsonl"), ids[n:])

    y = np.array([labels(r) for r in rows])
    source = np.array([r["meta"]["source"] for r in rows])
    elapsed = np.array([r[2] for r in raw[n:]])
    report = {"n": len(y), "positive": int(y.any(axis=1).sum()),
              "multi": int((y.sum(axis=1) > 1).sum()),
              "qwen_ms_p50_p95_p99": np.percentile(elapsed, [50, 95, 99]).tolist(),
              "qwen_seq_messages_per_second": float(1000/elapsed.mean()), "models": {}}
    for name, pred in predicted.items():
        report["models"][name] = metrics(y, pred)
        report["models"][name]["exact_by_source"] = {
            s: float((y[source == s] == pred[source == s]).all(axis=1).mean())
            for s in sorted(set(source))}
    report["qwen_head_minus"] = {name: paired(rows, y, predicted["qwen_head"], pred)
                                 for name, pred in predicted.items() if name != "qwen_head"}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
