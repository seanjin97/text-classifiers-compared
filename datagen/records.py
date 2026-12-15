"""Shared record utilities for the benchmark (schema v1, see docs/adr/0001 and 0004).

Draft format (easy to write by hand / by an LLM):
    {"id": "...", "text": "...",
     "events": [{"label": "DROPPED_OFF", "location_text": "blk 45" | null,
                 "clause_text": "DP liao blk 45"}],
     "meta": {"split": "test", "source": "llm_natural", "template_id": "...",
              "phenomena": ["acronym", ...]}}

Final format:
    {"id", "text", "events": [{"label", "location": [s, e] | null}],
     "meta": {..., "event_clauses": [[s, e], ...]}}

Offsets are half-open Python string (Unicode code point) indices.

CLI:
    python3 datagen/records.py convert DRAFT.jsonl OUT.jsonl
    python3 datagen/records.py validate FILE.jsonl [FILE.jsonl ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter

LABELS = (
    "PICKED_UP",
    "DROPPED_OFF",
    "NOT_PICKED_UP_NO_SHOW",
    "MISSING_NOT_FOUND",
    "RETURNED_CANCELLED",
)

PHENOMENA = (
    "acronym", "typo", "malay_hokkien", "chinese", "multi_event", "repeated_label",
    "mixed_realis", "relayed_report", "no_location",
    "request_decoy", "plan_decoy", "question_decoy", "conditional_decoy",
    "negation_decoy", "failed_delivery_decoy", "habitual_decoy", "chitchat",
)

DECOY_PHENOMENA = {
    "request_decoy", "plan_decoy", "question_decoy", "conditional_decoy",
    "negation_decoy", "failed_delivery_decoy", "habitual_decoy", "chitchat",
}


def _find_after(text: str, needle: str, start: int) -> int:
    i = text.find(needle, start)
    if i < 0:
        i = text.find(needle)
    return i


def convert_draft(d: dict) -> dict:
    text = d["text"]
    events, clauses = [], []
    cursor = 0
    for e in d.get("events", []):
        clause = e.get("clause_text") or text
        cs = _find_after(text, clause, cursor)
        if cs < 0:
            raise ValueError(f"{d['id']}: clause_text not found: {clause!r}")
        ce = cs + len(clause)
        loc = None
        lt = e.get("location_text")
        if lt:
            ls = text.find(lt, cs, ce)
            if ls < 0:
                raise ValueError(f"{d['id']}: location_text {lt!r} not inside clause {clause!r}")
            loc = [ls, ls + len(lt)]
        events.append({"label": e["label"], "location": loc})
        clauses.append([cs, ce])
        cursor = cs
    meta = dict(d.get("meta", {}))
    meta["event_clauses"] = clauses
    return {"id": d["id"], "text": text, "events": events, "meta": meta}


def validate_record(r: dict) -> list[str]:
    errs = []
    rid = r.get("id", "?")
    text = r.get("text")
    if not isinstance(text, str) or not text.strip():
        return [f"{rid}: empty text"]
    evs = r.get("events")
    if not isinstance(evs, list):
        return [f"{rid}: events not a list"]
    meta = r.get("meta", {})
    clauses = meta.get("event_clauses", [])
    if len(clauses) != len(evs):
        errs.append(f"{rid}: event_clauses length {len(clauses)} != events {len(evs)}")
    for i, e in enumerate(evs):
        if e.get("label") not in LABELS:
            errs.append(f"{rid}: bad label {e.get('label')!r}")
        loc = e.get("location")
        if loc is not None:
            if not (isinstance(loc, list) and len(loc) == 2 and 0 <= loc[0] < loc[1] <= len(text)):
                errs.append(f"{rid}: bad location {loc}")
            elif text[loc[0]:loc[1]] != text[loc[0]:loc[1]].strip():
                errs.append(f"{rid}: location has surrounding whitespace {text[loc[0]:loc[1]]!r}")
            elif i < len(clauses):
                cs, ce = clauses[i]
                if not (cs <= loc[0] and loc[1] <= ce):
                    errs.append(f"{rid}: location {loc} outside clause {clauses[i]}")
    for p in meta.get("phenomena", []):
        if p not in PHENOMENA:
            errs.append(f"{rid}: unknown phenomenon {p!r}")
    for k in ("split", "source", "template_id"):
        if k not in meta:
            errs.append(f"{rid}: meta.{k} missing")
    return errs


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "convert":
        rows = [convert_draft(d) for d in read_jsonl(argv[1])]
        write_jsonl(argv[2], rows)
        print(f"converted {len(rows)} -> {argv[2]}")
        return 0
    if len(argv) >= 2 and argv[0] == "validate":
        bad = 0
        for path in argv[1:]:
            rows = read_jsonl(path)
            ids = Counter(r.get("id") for r in rows)
            errs = [f"duplicate id {i}" for i, c in ids.items() if c > 1]
            for r in rows:
                errs += validate_record(r)
            labels = Counter(e["label"] for r in rows for e in r.get("events", []))
            none = sum(1 for r in rows if not r.get("events"))
            print(f"{path}: {len(rows)} rows, {none} with no event, labels={dict(labels)}, errors={len(errs)}")
            for e in errs[:20]:
                print("  ", e)
            bad += len(errs)
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
