#!/usr/bin/env bash
# Run from the repository root. Output directory must be new.
set -eu
out=${1:?Provide a new output directory}
mkdir "$out"
slice=${2:-hard}
gold=data/test_llm_$slice.jsonl
python -m src.llm.codex --gold "$gold" --raw results/raw/luna/"$slice".ndjson --out "$out/luna.jsonl"
python -m src.classical.rules predict --test "$gold" --out "$out/rules.jsonl"
for model in rules luna; do
    python -m src.eval.score --gold "$gold" --pred "$out/$model.jsonl" --out "$out/$model.json"
done
python -m src.eval.compare luna rules --gold "$gold" --pred-dir "$out" --out-dir "$out"
python -m src.eval.pairs "$gold" "$out/rules.jsonl" "$out/luna.jsonl" > "$out/paired.json"
if [ "$slice" = hard ]; then
    python -m src.eval.contrast "$gold" "$out/rules.jsonl" "$out/luna.jsonl" > "$out/contrast.json"
fi
