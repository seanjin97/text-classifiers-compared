"""Replay frozen 42-message fixture predictions without model calls."""
import json
import tempfile
from pathlib import Path

from codex import ROOT, resolve
from common import read
from compare import compare
from guide_check import examples
from nearest import run

gold = ROOT / "tests/fixtures/fixture.jsonl"
rows = read(gold)
with tempfile.TemporaryDirectory() as temp:
    local = Path(temp) / "nearest.jsonl"
    run(examples(), rows, local)
    baseline = {r["id"]: r for r in read(local)}
    for name in ("luna", "sol"):
        pred = Path(temp) / (name + ".jsonl")
        resolve([gold], [ROOT / "comparators/pilot" / (name + ".ndjson")], pred)
        result = compare(rows, baseline, {r["id"]: r for r in read(pred)})
        print(name, json.dumps(result["all"]))
