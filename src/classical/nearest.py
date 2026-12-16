"""Whole-message nearest neighbour with conservative location transfer."""
import argparse
import json
import pickle
from time import perf_counter, process_time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.eval.records import key, read, write


def transfer(row, text):
    # Match the literal words bordering each training span. Never copy an address.
    source = row["text"]
    spans = sorted(set(tuple(e["location"]) for e in row["events"] if e["location"]))
    locations = {}
    for i, (start, end) in enumerate(spans):
        left = source[spans[i-1][1] if i else 0:start]
        right = source[end:spans[i+1][0] if i+1 < len(spans) else None]
        if not left and not right:
            continue
        if any(anchor and text.count(anchor) != 1 for anchor in (left, right)):
            continue
        a = text.find(left) + len(left)
        b = text.find(right) if right else len(text)
        if a < b and text[a:b].strip() == text[a:b]:
            locations[start, end] = [a, b]
    return [{"label": e["label"], "location": locations.get(tuple(e["location"] or []))}
            for e in row["events"]]


class Nearest:
    def __init__(self, train):
        self.rows = [{"text": r["text"], "events": r["events"]} for r in train]
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                          dtype=np.float32, max_features=100000)
        self.index = self.vectorizer.fit_transform(r["text"] for r in self.rows).T.tocsr()

    def predict(self, texts):
        scores = self.vectorizer.transform(texts) @ self.index
        for i, text in enumerate(texts):
            row = scores.getrow(i)
            if not row.nnz:
                yield []
                continue
            best = row.indices[row.data == row.data.max()].min()
            yield transfer(self.rows[best], text)


def check(train, test):
    if {r["id"] for r in train} & {r["id"] for r in test}:
        raise ValueError("Overlapping IDs")
    for row in train:
        if row.get("meta", {}).get("split", "train") != "train":
            raise ValueError("Non-training row")
        for event in row["events"]:
            key(event, row["text"])


def run(train, test, output):
    check(train, test)
    texts = [r["text"] for r in test]
    start = perf_counter()
    model = Nearest(train)
    fit = perf_counter() - start
    for i in range(50):
        next(model.predict([texts[i % len(texts)]]))
    predictions, latency = [], []
    cpu = process_time()
    for text in texts:
        start = perf_counter()
        predictions.append(next(model.predict([text])))
        latency.append(1000 * (perf_counter() - start))
    cpu = process_time() - cpu
    start = perf_counter()
    batched = [p for i in range(0, len(texts), 64)
               for p in model.predict(texts[i:i+64])]
    elapsed = perf_counter() - start
    if batched != predictions:
        raise RuntimeError("Batch predictions differ")
    write(output, ({"id": r["id"], "events": p, "valid": True} for r, p in zip(test, predictions)))
    print(json.dumps(dict(n=len(test), fit_s=fit, serialized_bytes=len(pickle.dumps(model)),
                          p50_p95_p99_ms=np.percentile(latency, [50, 95, 99]).tolist(),
                          cpu_s_per_1k=cpu * 1000 / len(test), batch64_msg_s=len(test)/elapsed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    run(read(args.train), read(args.test), args.output)
