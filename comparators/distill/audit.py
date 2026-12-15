"""Read-only ADR 0008 split checks. Run from repository root."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.distill.build_transfer import town_regex


def read(*paths):
    return [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]


def normalized(text):
    return re.sub(r"\d", "#", " ".join(text.lower().split()))


def grams(text):
    s = normalized(text)
    return {s[i:i+5] for i in range(max(1, len(s)-4))}


def overlaps(reference, candidates, hits=None):
    """Count candidate rows with a normalized exact or >=0.8 Jaccard match."""
    index = defaultdict(list)
    lengths = []
    exact = {normalized(r["text"]) for r in reference}
    for i, row in enumerate(reference):
        tokens = grams(row["text"])
        lengths.append(len(tokens))
        for token in tokens:
            index[token].append(i)
    matches = Counter(exact=0, near_only=0)
    for row in candidates:
        if normalized(row["text"]) in exact:
            if hits is not None:
                hits.append(row["id"])
            matches["exact"] += 1
            continue
        tokens = grams(row["text"])
        counts = Counter(i for t in tokens for i in index[t])
        if any(5*n >= 4*(len(tokens)+lengths[i]-n) for i, n in counts.items()):
            if hits is not None:
                hits.append(row["id"])
            matches["near_only"] += 1
    return dict(matches)


def verify_inputs(rows, batches):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated transfer ID")
    if batches != [{k: r[k] for k in ("id", "text")} for r in rows]:
        raise ValueError("Blinded batch schema, order or contents changed")


def main():
    root = Path("data/distill")
    train, dev = [read(root / f"transfer_{s}.jsonl") for s in ("train", "dev")]
    test = read(*sorted(Path("data").glob("test_*.jsonl")))
    base = read(Path("data/train.jsonl"))
    paths = sorted((root / "teacher_inputs").glob("batch_*.jsonl"))
    transfer = train + dev
    verify_inputs(transfer, read(*paths))
    if len(test) != 2000 or len(base) != 7500 or not train or not dev:
        raise ValueError("Unexpected split sizes")
    if len({r["id"] for r in transfer + test + base}) != len(transfer + test + base):
        raise ValueError("ID collision")
    for split, rows in (("transfer_train", train), ("transfer_dev", dev)):
        if any(r["meta"]["split"] != split or r["meta"]["source"] != "llm_transfer" for r in rows):
            raise ValueError("Transfer provenance mismatch")
    town = town_regex()
    dev_hits, test_hits = [], []
    print(json.dumps(dict(train=len(train), dev=len(dev), batches=len(paths),
                          test_towns=sum(bool(town.search(r["text"])) for r in transfer),
                          transfer_vs_test=overlaps(test, transfer),
                          dev_vs_transfer_train=overlaps(train, dev, dev_hits),
                          dev_vs_base_train=overlaps(base, dev, dev_hits),
                          test_vs_base_train=overlaps(base, test, test_hits),
                          dev_review_ids=sorted(set(dev_hits)), test_review_ids=sorted(test_hits)), indent=2))


if __name__ == "__main__":
    main()
