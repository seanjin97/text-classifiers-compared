"""ADR 0005 pipeline: rule clause splitter -> TF-IDF + one-vs-rest LR clause classifier
-> CRF BIO location tagger.

    python3 -m src.classical.tfidf_crf train --train data/train.jsonl --dev data/dev.jsonl --model-dir models/tfidf_crf
    python3 -m src.classical.tfidf_crf predict --test data/test_*.jsonl --model-dir models/tfidf_crf --out results/predictions/tfidf_crf.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import sklearn_crfsuite
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from src.classical.common import read_many, write_predictions
from src.classical.text import in_gazetteer_cue, split_clauses, tokenize

LABELS = ("PICKED_UP", "DROPPED_OFF", "NOT_PICKED_UP_NO_SHOW", "MISSING_NOT_FOUND", "RETURNED_CANCELLED")
MIN_CLAUSE_OVERLAP = 0.5


# ------------------------------------------------------------------ data prep
def clause_examples(rec: dict):
    """Yield (clause_start, clause_end, labels, location_spans) for each rule-split clause.
    A gold event is assigned to a clause when >= 50% of the clause lies inside the event's
    evidencing clause (meta.event_clauses); the event's location goes to the clause containing it."""
    text = rec["text"]
    ecs = rec.get("meta", {}).get("event_clauses", [])
    for s, e in split_clauses(text):
        labels, locs = [], []
        for ev, (cs, ce) in zip(rec["events"], ecs):
            ov = min(e, ce) - max(s, cs)
            if ov > 0 and ov / (e - s) >= MIN_CLAUSE_OVERLAP:
                if ev["label"] not in labels:
                    labels.append(ev["label"])
                loc = ev["location"]
                if loc and s <= loc[0] and loc[1] <= e and tuple(loc) not in locs:
                    locs.append(tuple(loc))
        yield s, e, labels, locs


# ------------------------------------------------------------------ CRF features
def _shape(t: str) -> str:
    out = []
    for c in t:
        k = "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        if not out or out[-1] != k:
            out.append(k)
    return "".join(out)


def _tok_feats(toks, i, prefix=""):
    t = toks[i][0]
    lo = t.lower()
    return {
        prefix + "lower": lo, prefix + "shape": _shape(t), prefix + "isdigit": t.isdigit(),
        prefix + "gaz": in_gazetteer_cue(t), prefix + "unit": t.startswith("#") and "-" in t,
        prefix + "postal": len(t) == 7 and t[0] in "sS" and t[1:].isdigit() or (len(t) == 6 and t.isdigit()),
        prefix + "title": t.istitle(), prefix + "upper": t.isupper(), prefix + "cjk": "一" <= t[0] <= "鿿",
    }


def token_features(toks, i):
    f = _tok_feats(toks, i)
    lo = toks[i][0].lower()
    f.update({"bias": 1.0, "p2": lo[:2], "p3": lo[:3], "s2": lo[-2:], "s3": lo[-3:], "len": min(len(lo), 8)})
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(toks):
            nf = _tok_feats(toks, j, prefix=f"{off:+d}:")
            for k in ("lower", "shape", "gaz", "isdigit"):
                f[f"{off:+d}:{k}"] = nf[f"{off:+d}:{k}"]
        else:
            f["BOS" if off < 0 else "EOS"] = True
    return f


def bio_tags(toks, spans):
    tags = ["O"] * len(toks)
    for ls, le in spans:
        first = True
        for k, (_, s, e) in enumerate(toks):
            if s >= ls and e <= le:
                tags[k] = "B" if first else "I"
                first = False
    return tags


def first_span(toks, tags):
    start = end = None
    for (_, s, e), tg in zip(toks, tags):
        if tg == "B" or (tg == "I" and start is None):
            if start is not None:
                break
            start, end = s, e
        elif tg == "I" and start is not None:
            end = e
        elif start is not None:
            break
    return [start, end] if start is not None else None


# ------------------------------------------------------------------ model
def build_classifier():
    feats = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
                                 lowercase=True, sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True, min_df=1)),
    ])
    try:  # sklearn >= 1.10 deprecates C in favour of alpha = 1/C
        lr = LogisticRegression(class_weight="balanced", alpha=0.1, max_iter=2000)
    except TypeError:
        lr = LogisticRegression(class_weight="balanced", C=10.0, max_iter=2000)
    return Pipeline([("tfidf", feats), ("ovr", OneVsRestClassifier(lr))])


def _y_matrix(label_lists):
    return np.array([[int(l in ls) for l in LABELS] for ls in label_lists])


def tune_thresholds(proba, Y):
    th = []
    for j in range(len(LABELS)):
        best, best_f = 0.5, -1.0
        if Y[:, j].sum() == 0:
            th.append(0.5)
            continue
        for t in np.arange(0.05, 0.951, 0.05):
            pred = proba[:, j] >= t
            tp = int((pred & (Y[:, j] == 1)).sum())
            fp = int((pred & (Y[:, j] == 0)).sum())
            fn = int((~pred & (Y[:, j] == 1)).sum())
            f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if f > best_f + 1e-12:
                best, best_f = float(t), f
        th.append(round(best, 2))
    return th


def train(train_paths, dev_paths, model_dir):
    t0 = time.perf_counter()
    os.makedirs(model_dir, exist_ok=True)
    tr, dv = read_many(train_paths), read_many(dev_paths)
    X, labs, crf_X, crf_y = [], [], [], []
    for r in tr:
        for s, e, ls, locs in clause_examples(r):
            X.append(r["text"][s:e])
            labs.append(ls)
            if ls:  # CRF only sees event-bearing clauses: location of decoys is unlabelled by design
                toks = tokenize(r["text"], s, e)
                crf_X.append([token_features(toks, i) for i in range(len(toks))])
                crf_y.append(bio_tags(toks, locs))
    clf = build_classifier()
    t1 = time.perf_counter()
    clf.fit(X, _y_matrix(labs))
    t_clf = time.perf_counter() - t1
    dX, dlabs = [], []
    for r in dv:
        for s, e, ls, _ in clause_examples(r):
            dX.append(r["text"][s:e])
            dlabs.append(ls)
    thresholds = tune_thresholds(clf.predict_proba(dX), _y_matrix(dlabs)) if dX else [0.5] * len(LABELS)
    t2 = time.perf_counter()
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150,
                               all_possible_transitions=True, model_filename=os.path.join(model_dir, "crf.crfsuite"))
    crf.fit(crf_X, crf_y)
    t_crf = time.perf_counter() - t2
    joblib.dump(clf, os.path.join(model_dir, "clf.joblib"))
    log = {"training_seconds": time.perf_counter() - t0, "classifier_fit_seconds": t_clf, "crf_fit_seconds": t_crf,
           "n_train_clauses": len(X), "n_crf_sequences": len(crf_X), "thresholds": dict(zip(LABELS, thresholds))}
    with open(os.path.join(model_dir, "thresholds.json"), "w") as f:
        json.dump({"thresholds": thresholds, "labels": list(LABELS)}, f)
    with open(os.path.join(model_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"tfidf_crf trained in {log['training_seconds']:.1f}s "
          f"(clf {t_clf:.1f}s, crf {t_crf:.1f}s); clauses={len(X)} thresholds={log['thresholds']}")
    return log


class Predictor:
    def __init__(self, model_dir="models/tfidf_crf"):
        self.model_dir = model_dir
        self.clf = joblib.load(os.path.join(model_dir, "clf.joblib"))
        with open(os.path.join(model_dir, "thresholds.json")) as f:
            self.th = np.array(json.load(f)["thresholds"])
        self.crf = sklearn_crfsuite.CRF(model_filename=os.path.join(model_dir, "crf.crfsuite"))

    def model_paths(self):
        return [os.path.join(self.model_dir, n) for n in ("clf.joblib", "thresholds.json", "crf.crfsuite")]

    def predict_batch(self, texts):
        return self.predict_batch_conf(texts)[0]

    def predict_batch_conf(self, texts):
        """-> (events per message, confidence per message).
        confidence = min over the message's clauses of |p_max - th_max|, where p_max is the clause's highest
        label probability and th_max that label's tuned threshold (small = a clause close to the decision
        boundary = unsure).  Messages with no clauses get 1.0.  Default outputs are unchanged."""
        clauses = [(k, s, e) for k, t in enumerate(texts) for s, e in split_clauses(t)]
        out = [[] for _ in texts]
        conf = [1.0] * len(texts)
        if not clauses:
            return out, conf
        proba = self.clf.predict_proba([texts[k][s:e] for k, s, e in clauses])
        hit = proba >= self.th
        jmax = proba.argmax(axis=1)
        margin = np.abs(proba[np.arange(len(clauses)), jmax] - self.th[jmax])
        for (k, _, _), m in zip(clauses, margin):
            conf[k] = min(conf[k], float(m))
        todo = [i for i in range(len(clauses)) if hit[i].any()]
        feats, toks_all = [], []
        for i in todo:
            k, s, e = clauses[i]
            toks = tokenize(texts[k], s, e)
            toks_all.append(toks)
            feats.append([token_features(toks, j) for j in range(len(toks))])
        tags = self.crf.predict(feats) if feats else []
        for i, toks, tg in zip(todo, toks_all, tags):
            k, s, e = clauses[i]
            loc = first_span(toks, tg)
            order = sorted(np.flatnonzero(hit[i]), key=lambda j: -proba[i, j])
            for j in sorted(order):
                out[k].append({"label": LABELS[j], "location": loc})
        return out, conf

    def predict(self, text):
        return self.predict_batch([text])[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--dev", nargs="+", required=True)
    t.add_argument("--model-dir", default="models/tfidf_crf")
    p = sub.add_parser("predict")
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--model-dir", default="models/tfidf_crf")
    p.add_argument("--out", required=True)
    p.add_argument("--with-confidence", action="store_true",
                   help="add a `confidence` field (min clause margin |p_max - threshold|) to each prediction line")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.train, a.dev, a.model_dir)
    else:
        rows = read_many(a.test)
        pr = Predictor(a.model_dir)
        if a.with_confidence:
            evs, conf = pr.predict_batch_conf([r["text"] for r in rows])
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            with open(a.out, "w", encoding="utf-8") as f:
                for r, e, c in zip(rows, evs, conf):
                    f.write(json.dumps({"id": r["id"], "events": e, "valid": True, "confidence": c}, ensure_ascii=False) + "\n")
        else:
            write_predictions(a.out, [r["id"] for r in rows], pr.predict_batch([r["text"] for r in rows]))
        print(f"tfidf_crf: wrote {len(rows)} predictions -> {a.out}")


if __name__ == "__main__":
    main()
