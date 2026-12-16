"""Pairwise diagnostics alongside the canonical ADR 0007 scorer."""
import argparse
import json
from collections import Counter, defaultdict

from src.eval.records import key, read


def outcome(row, pred):
    truth = Counter(key(e, row["text"]) for e in row["events"])
    try:
        if pred.get("valid", True) is not True or pred.get("invalid") or not isinstance(pred["events"], list):
            return "invalid"
        guess = Counter(key(e, row["text"]) for e in pred["events"])
    except (KeyError, ValueError, TypeError):
        return "invalid"
    if guess == truth:
        return "exact"
    if not truth:
        return "false_event"
    if Counter(x[0] for x in guess.elements()) == Counter(x[0] for x in truth.elements()):
        return "location_only_error"
    return "label_error"


def compare(gold, a, b):
    ids = {r["id"] for r in gold}
    if (set(a) | set(b)) - ids:
        raise ValueError("Unexpected prediction ID")
    counts = defaultdict(Counter)
    for row in gold:
        x, y = [outcome(row, system.get(row["id"], {})) for system in (a, b)]
        pair = { (True, True): "both", (False, False): "neither",
                 (True, False): "a_only", (False, True): "b_only"}[x == "exact", y == "exact"]
        meta = row.get("meta", {})
        slices = ["all", "source/" + meta.get("source", "unknown"),
                  "positive" if row["events"] else "negative"]
        if len(row["events"]) > 1:
            slices.append("multi")
        for group in slices:
            counts[group].update(["n", pair, "a_" + x, "b_" + y])
    for c in counts.values():
        c["delta_pp_b_minus_a"] = 100 * (c["b_only"] - c["a_only"]) / c["n"]
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gold", "a", "b"):
        parser.add_argument(name)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.gold), *({r["id"]: r for r in read(p)}
                                               for p in [args.a, args.b])), indent=2))
