"""Validate blind Codex batches and run the repository's shared quote resolver."""
import argparse
import subprocess
import sys
from pathlib import Path

from src.eval.records import read

ROOT = Path(__file__).resolve().parents[2]


def validate(gold, raw):
    expected = [r["id"] for p in gold for r in read(p)]
    actual = [r["id"] for p in raw for r in read(p)]
    if len(set(expected)) != len(expected) or actual != expected:
        raise ValueError("Duplicate, unexpected, missing or out-of-order IDs. Preserve raw batches.")
    return len(expected)


def resolve(gold, raw, output):
    n = validate(gold, raw)
    if output.exists():
        raise FileExistsError(output)
    subprocess.run([sys.executable, "-m", "src.llm.resolve", "--gold", *gold,
                    "--raw", *raw, "--out", output], cwd=ROOT, check=True)
    rows = read(output)
    if len(rows) != n:
        raise ValueError("Incomplete output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", nargs="+", required=True, type=Path)
    parser.add_argument("--raw", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    resolve([p.resolve() for p in args.gold], [p.resolve() for p in args.raw], args.out.resolve())
