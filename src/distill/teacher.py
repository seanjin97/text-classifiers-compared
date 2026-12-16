"""Resolve Sonnet teacher outputs on the transfer set into gold-format training files (ADR 0008).

    python3 -m src.distill.teacher [--raw 'results/raw/distill_teacher/outputs/*.jsonl']

Raw lines: {"id","events":[{"label","location_text"}]} (same as results/raw/sonnet55/outputs).  Resolution
reuses src.llm.resolve.resolve_events; messages it marks invalid (or with no raw line) are dropped.
Writes data/distill/transfer_{train,dev}_teacher.jsonl (teacher events + meta.event_clauses) and
results/distill/teacher_vs_generator.json (teacher labels scored against generator labels = label noise).

Clause alignment (events have no evidence clause): clauses = split_clauses(text).
  * event with a location -> the clause containing the whole location;
  * null-location events, in order -> first not-yet-used clause whose text matches that label's cue words
    (lexicons from src/classical/rules.py), else the first unused clause;
  * anything ambiguous (location straddles clauses, more events than clauses / no unused clause left)
    -> the whole message span [0, len(text)].
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, ".")
from src.classical.rules import _LEX  # noqa: E402
from src.classical.text import split_clauses  # noqa: E402
from src.eval.score import aggregate, message_stats  # noqa: E402
from src.llm.resolve import resolve_events  # noqa: E402


def cue_match(label: str, clause_text: str) -> bool:
    return any(p.search(clause_text) for p in _LEX[label])


def align_clauses(text: str, events: list[dict]) -> list[list[int]]:
    clauses = [list(c) for c in split_clauses(text)]
    whole = [0, len(text)]
    out: list[list[int] | None] = [None] * len(events)
    used: set[int] = set()
    for i, e in enumerate(events):
        loc = e["location"]
        if loc is None:
            continue
        hit = [k for k, (s, t) in enumerate(clauses) if s <= loc[0] and loc[1] <= t]
        if len(hit) == 1:
            out[i] = clauses[hit[0]]; used.add(hit[0])
        else:
            out[i] = whole
    for i, e in enumerate(events):
        if e["location"] is not None:
            continue
        free = [k for k in range(len(clauses)) if k not in used]
        if not free:
            out[i] = whole
            continue
        pick = next((k for k in free if cue_match(e["label"], text[clauses[k][0]:clauses[k][1]])), free[0])
        used.add(pick)
        out[i] = clauses[pick]
    return out


def read_raw(pattern):
    raw, bad = {}, 0
    for p in sorted(glob.glob(pattern)):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line); raw[r["id"]] = r
            except Exception:
                bad += 1
    return raw, bad


def build(raw_glob, data_dir="data/distill", stats_path="results/distill/teacher_vs_generator.json"):
    raw, bad_lines = read_raw(raw_glob)
    stats_res = {"missing": 0, "bad_label": 0, "unresolved_quote": 0, "valid": 0}
    summary = {"unparseable_lines": bad_lines, "raw_lines": len(raw)}
    msg_stats, label_dist, whole_span = [], Counter(), 0
    n_in, n_out = 0, {}
    for split in ("train", "dev"):
        rows = [json.loads(l) for l in open(os.path.join(data_dir, f"transfer_{split}.jsonl"), encoding="utf-8") if l.strip()]
        out = []
        for r in rows:
            n_in += 1
            res = resolve_events(r["text"], raw.get(r["id"]), stats_res)
            if not res["valid"]:
                continue
            ecl = align_clauses(r["text"], res["events"])
            whole_span += sum(1 for c in ecl if c == [0, len(r["text"])] and len(r["text"]) > 0) if len(ecl) else 0
            meta = {**r["meta"], "event_clauses": ecl, "label_source": "teacher"}
            out.append({"id": r["id"], "text": r["text"], "events": res["events"], "meta": meta})
            label_dist.update(e["label"] for e in res["events"])
            msg_stats.append(message_stats(r, {"id": r["id"], "events": res["events"], "valid": True}))
        path = os.path.join(data_dir, f"transfer_{split}_teacher.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        n_out[split] = len(out)
        print(f"{path}: {len(out)}/{len(rows)}")
    agg = aggregate(msg_stats, None) if msg_stats else {}
    keep = ("n_messages", "exact_match", "exact_match_event_bearing", "event_strict", "event_lenient",
            "event_label_only", "location_span", "false_event_rate", "n_gold_empty", "macro_f1_label_only")
    res = {"n_transfer": n_in, "n_resolved": len(msg_stats), "n_dropped_invalid_or_missing": n_in - len(msg_stats),
           "resolver_counts": stats_res, "kept": n_out, "teacher_label_distribution": dict(label_dist),
           "events_with_whole_message_clause": whole_span, **summary,
           "note": "teacher labels scored against generator labels (gold) over messages the resolver accepted; "
                   "teacher/label noise estimate, a lower bound",
           "teacher_vs_generator": {k: agg[k] for k in keep if k in agg}}
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(res, f, indent=2, default=lambda o: None if o != o else float(o))
    print(json.dumps({k: res[k] for k in ("n_transfer", "n_resolved", "resolver_counts")}))
    if agg:
        print(f"teacher vs generator: exact={agg['exact_match']:.3f} strictF1={agg['event_strict']['f1']:.3f} "
              f"labelF1={agg['event_label_only']['f1']:.3f} FER={agg['false_event_rate']}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw/distill_teacher/outputs/*.jsonl")
    ap.add_argument("--data-dir", default="data/distill")
    ap.add_argument("--stats", default="results/distill/teacher_vs_generator.json")
    a = ap.parse_args(argv)
    build(a.raw, a.data_dir, a.stats)


if __name__ == "__main__":
    main()
