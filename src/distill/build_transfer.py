"""Build the ADR 0008 transfer set from generator drafts.

    python3 -m src.distill.build_transfer [--raw 'data/distill/raw/xfer_*.draft.jsonl'] [--seed 2026]

Pipeline per draft line: convert_draft + validate_record (failures skipped and counted), then
  (a) drop messages mentioning any TEST_TOWNS name/alias/street/mall/mrt/hub/ind/condo (case-insensitive,
      word-boundary),
  (b) drop normalised-exact duplicates inside the set (lowercase, collapse whitespace, digits -> #),
  (c) drop near-duplicates of any test message (character 5-gram Jaccard >= 0.8 on normalised text).
Filters apply in that order; counts are of records reaching each filter.  Survivors are shuffled
(seed 2026) and split 90/10 into data/distill/transfer_{train,dev}.jsonl (generator labels as events).
Blinded teacher inputs (id + text) go to data/distill/teacher_inputs/batch_XX.jsonl (250 per batch,
train then dev).  Stats: results/distill/transfer_stats.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from datagen.locations import TEST_TOWNS  # noqa: E402
from datagen.records import convert_draft, validate_record  # noqa: E402

TEST_FILES = ["data/test_programmatic.jsonl", "data/test_llm_natural.jsonl", "data/test_llm_hard.jsonl"]
NGRAM = 5
JACCARD = 0.8


# ------------------------------------------------------------------ filters
def test_town_terms(lines=TEST_TOWNS) -> list[str]:
    """Every name/alias/street/mall/mrt/hub/ind/condo string from the TEST_TOWNS spec lines."""
    terms = []
    for ln in lines:
        parts = ln.split("|")
        terms += [n for n in parts[0].split("/") if n]
        terms += [s for s in parts[2].split(",") if s]
        for p in parts[3:]:
            _, v = p.split("=", 1)
            for entry in v.split(","):
                terms += [a for a in entry.split("/") if a]
    return sorted(set(t.strip() for t in terms if t.strip()), key=lambda t: (-len(t), t))


def town_regex(terms=None) -> re.Pattern:
    terms = terms if terms is not None else test_town_terms()
    alts = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in terms)
    return re.compile(rf"(?<!\w)(?:{alts})(?!\w)", re.I)


def normalise(text: str) -> str:
    return re.sub(r"\d", "#", re.sub(r"\s+", " ", text.lower()).strip())


def shingles(text: str, n: int = NGRAM) -> frozenset[str]:
    t = normalise(text)
    if len(t) <= n:
        return frozenset([t])
    return frozenset(t[i:i + n] for i in range(len(t) - n + 1))


def jaccard(a, b) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


class NearDupIndex:
    """Prefix-filter inverted index over reference shingle sets (exact Jaccard on candidates)."""

    def __init__(self, ref_texts, threshold=JACCARD):
        self.t = threshold
        self.ref = [shingles(x) for x in ref_texts]
        self.freq = Counter(s for sh in self.ref for s in sh)
        self.post = defaultdict(list)
        for i, sh in enumerate(self.ref):
            for s in self._prefix(sh):
                self.post[s].append(i)

    def _prefix(self, sh):
        order = sorted(sh, key=lambda s: (self.freq.get(s, 0), s))
        k = len(order) - math.ceil(self.t * len(order) - 1e-9) + 1
        return order[:max(k, 1)]

    def max_similarity(self, text) -> float:
        sh = shingles(text)
        cands = {i for s in self._prefix(sh) for i in self.post.get(s, ())}
        return max((jaccard(sh, self.ref[i]) for i in cands), default=0.0)

    def is_near_dup(self, text) -> bool:
        return self.max_similarity(text) >= self.t


# ------------------------------------------------------------------ build
def read_drafts(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build(raw_glob, seed=2026, test_files=TEST_FILES, out_dir="data/distill",
          stats_path="results/distill/transfer_stats.json", batch_size=250, dev_frac=0.1):
    town_re = town_regex()
    test_texts = []
    for p in test_files:
        test_texts += [json.loads(l)["text"] for l in open(p, encoding="utf-8") if l.strip()]
    idx = NearDupIndex(test_texts)
    test_norm = {normalise(t) for t in test_texts}

    shards = {}
    kept, seen = [], set()
    for path in sorted(glob.glob(raw_glob)):
        name = os.path.basename(path).split(".")[0]
        c = Counter()
        for d in read_drafts(path):
            c["read"] += 1
            try:
                rec = convert_draft(d)
                if validate_record(rec):
                    raise ValueError("invalid")
            except Exception:
                c["invalid_or_unconvertible"] += 1
                continue
            text = rec["text"]
            if town_re.search(text):
                c["drop_test_town"] += 1
                continue
            n = normalise(text)
            if n in seen:
                c["drop_exact_duplicate"] += 1
                continue
            seen.add(n)
            if n in test_norm or idx.is_near_dup(text):
                c["drop_near_dup_of_test"] += 1
                continue
            c["kept"] += 1
            kept.append(rec)
        shards[name] = dict(c)

    rng = random.Random(seed)
    rng.shuffle(kept)
    n_dev = int(round(len(kept) * dev_frac))
    dev, train = kept[:n_dev], kept[n_dev:]
    for r in train:
        r["meta"]["split"] = "transfer_train"
    for r in dev:
        r["meta"]["split"] = "transfer_dev"
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("transfer_train", train), ("transfer_dev", dev)):
        with open(os.path.join(out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ti = os.path.join(out_dir, "teacher_inputs")
    os.makedirs(ti, exist_ok=True)
    for old in glob.glob(os.path.join(ti, "batch_*.jsonl")):
        os.remove(old)
    allrows = train + dev
    nb = 0
    for b in range(0, len(allrows), batch_size):
        with open(os.path.join(ti, f"batch_{nb:02d}.jsonl"), "w", encoding="utf-8") as f:
            for r in allrows[b:b + batch_size]:
                f.write(json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n")
        nb += 1

    tot = Counter()
    for s in shards.values():
        tot.update(s)
    labels = Counter(e["label"] for r in kept for e in r["events"])
    stats = {
        "seed": seed, "per_shard": shards, "totals": dict(tot),
        "n_train": len(train), "n_dev": len(dev), "n_teacher_batches": nb,
        "filters": {"town_terms": len(test_town_terms()), "ngram": NGRAM, "jaccard_threshold": JACCARD,
                    "order": ["invalid_or_unconvertible", "drop_test_town", "drop_exact_duplicate", "drop_near_dup_of_test"]},
        "label_distribution": dict(labels),
        "messages_by_n_events": dict(sorted(Counter(len(r["events"]) for r in kept).items())),
        "no_event_share": (sum(1 for r in kept if not r["events"]) / len(kept)) if kept else None,
        "distinct_normalised_skeletons": len({normalise(r["text"]) for r in kept}),
    }
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: stats[k] for k in ("totals", "n_train", "n_dev", "n_teacher_batches", "no_event_share")}))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/distill/raw/xfer_*.draft.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", default="data/distill")
    ap.add_argument("--stats", default="results/distill/transfer_stats.json")
    a = ap.parse_args(argv)
    build(a.raw, a.seed, out_dir=a.out_dir, stats_path=a.stats)


if __name__ == "__main__":
    main()
