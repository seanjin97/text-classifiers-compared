"""Resolve LLM outputs (verbatim location quotes) into shared prediction records.

LLM raw line: {"id", "events": [{"label", "location_text": str | null}]}
Output line:  {"id", "events": [{"label", "location": [s, e] | null}], "valid": bool}

A message is invalid if its raw line is missing or unparseable, has an unknown label,
or a location quote that is not a substring of the text (ADR 0006).
Quotes resolve left to right: each search starts at the previous resolved quote's start,
so repeated places map to successive occurrences.

python3 -m src.llm.resolve --gold data/test_*.jsonl --raw results/raw/sonnet55/*.jsonl --out results/predictions/sonnet55_zeroshot.jsonl
"""
import argparse, json, sys

sys.path.insert(0, ".")
from datagen.records import LABELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gold", nargs="+", required=True)
ap.add_argument("--raw", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

texts = {}
for p in a.gold:
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); texts[r["id"]] = r["text"]
raw = {}
bad_lines = 0
for p in a.raw:
    for l in open(p, encoding="utf-8"):
        if not l.strip():
            continue
        try:
            r = json.loads(l); raw[r["id"]] = r
        except Exception:
            bad_lines += 1

stats = {"missing": 0, "bad_label": 0, "unresolved_quote": 0, "valid": 0}
with open(a.out, "w", encoding="utf-8") as out:
    for mid, text in texts.items():
        r = raw.get(mid)
        rec = {"id": mid, "events": [], "valid": True}
        if r is None or not isinstance(r.get("events"), list):
            stats["missing"] += 1; rec["valid"] = False
        else:
            cursor = 0
            for e in r["events"]:
                lab = e.get("label")
                if lab not in LABELS:
                    stats["bad_label"] += 1; rec["valid"] = False; break
                q = e.get("location_text")
                loc = None
                if q:
                    q = q.strip()
                    i = text.find(q, cursor)
                    if i < 0:
                        i = text.find(q)
                    if i < 0:
                        stats["unresolved_quote"] += 1; rec["valid"] = False; break
                    loc = [i, i + len(q)]; cursor = i
                rec["events"].append({"label": lab, "location": loc})
        if not rec["valid"]:
            rec["events"] = []
        else:
            stats["valid"] += 1
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(json.dumps({"messages": len(texts), "unparseable_lines": bad_lines, **stats}))
