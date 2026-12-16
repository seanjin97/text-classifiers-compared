"""Measure warm batch-one CPU inference on the test messages after the model run."""
from time import perf_counter
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.eval.qwen import HERE, SPLITS, labels, read


def measure(predict, values):
    for i in range(50):
        predict(values[i])
    times = []
    for v in values:
        start = perf_counter()
        predict(v)
        times.append(1000 * (perf_counter() - start))
    return {"p50_p95_p99_ms": np.percentile(times, [50, 95, 99]).tolist(),
            "mean_ms": float(np.mean(times))}


if __name__ == "__main__":
    dev = read("data/dev.jsonl")
    test = sum([read(f"data/{s}.jsonl") for s in SPLITS[1:]], [])
    y = np.array([labels(r)[:5] for r in dev])
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)
    char = OneVsRestClassifier(LogisticRegression(max_iter=1000))
    char.fit(vec.fit_transform(r["text"] for r in dev), y)
    data = read(HERE / "logits.ndjson")
    assert [r[0] for r in data] == [r["id"] for r in dev + test]
    scores = np.array([r[1] for r in data])
    head = OneVsRestClassifier(LogisticRegression(max_iter=1000))
    head.fit(scores[:len(dev), :5] - scores[:len(dev), 5:], y)
    print(json.dumps({
        "char_lr": measure(lambda s: char.predict(vec.transform([s])), [r["text"] for r in test]),
        "head_only": measure(lambda s: head.predict([s[:5] - s[5]]), scores[len(dev):])
    }, indent=2))
