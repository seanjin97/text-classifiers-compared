"""Write blinded LLM input batches (id + text only) from the gold test files.

python3 -m src.llm.make_batches --out DIR --size 250 data/test_*.jsonl
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=250)
ap.add_argument("gold", nargs="+")
a = ap.parse_args()
rows = []
for p in a.gold:
    with open(p, encoding="utf-8") as f:
        rows += [json.loads(l) for l in f if l.strip()]
os.makedirs(a.out, exist_ok=True)
for b in range(0, len(rows), a.size):
    path = os.path.join(a.out, f"batch_{b // a.size:02d}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows[b:b + a.size]:
            f.write(json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n")
print(f"{len(rows)} messages -> {(len(rows) + a.size - 1) // a.size} batches in {a.out}")
