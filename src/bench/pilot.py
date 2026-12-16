"""Replay frozen 42-message fixture predictions without model calls."""
import json
import tempfile
from pathlib import Path

from src.llm.codex import ROOT, resolve
from src.eval.records import read
from src.eval.pairs import compare
from src.bench.guide_check import examples
from src.classical.nearest import run

gold = ROOT / "tests/fixtures/fixture.jsonl"
rows = read(gold)
with tempfile.TemporaryDirectory() as temp:
    local = Path(temp) / "nearest.jsonl"
    run(examples(), rows, local)
    baseline = {r["id"]: r for r in read(local)}
    for name in ("luna", "sol"):
        pred = Path(temp) / (name + ".jsonl")
        resolve([gold], [ROOT / "results/raw/pilot" / (name + ".ndjson")], pred)
        result = compare(rows, baseline, {r["id"]: r for r in read(pred)})
        print(name, json.dumps(result["all"]))
