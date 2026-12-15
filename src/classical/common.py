"""Shared I/O helpers for the local systems."""
from __future__ import annotations

import glob
import json
import os


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def expand(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        out += sorted(glob.glob(p)) or [p]
    return out


def read_many(paths: list[str]) -> list[dict]:
    rows = []
    for p in expand(paths):
        rows += read_jsonl(p)
    return rows


def write_predictions(path: str, ids: list[str], preds: list[list[dict]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, ev in zip(ids, preds):
            f.write(json.dumps({"id": i, "events": ev, "valid": True}, ensure_ascii=False) + "\n")


def dedupe_events(events: list[dict]) -> list[dict]:
    return events
