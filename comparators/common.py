"""Small JSONL boundary shared by the independent comparators."""
import json
from pathlib import Path

LABELS = {"PICKED_UP", "DROPPED_OFF", "NOT_PICKED_UP_NO_SHOW",
          "MISSING_NOT_FOUND", "RETURNED_CANCELLED"}


def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError(f"Empty input or duplicate IDs in {path}")
    return rows


def write(path, rows):
    with open(path, "x", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def key(event, text):
    label, span = event["label"], event["location"]
    if label not in LABELS:
        raise ValueError(label)
    if span is None:
        return label, None
    start, end = span
    if (not isinstance(span, list) or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(text)):
        raise ValueError(span)
    return label, (start, end)
