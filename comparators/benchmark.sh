#!/usr/bin/env bash
# From repository root. Keep models and predictions in a fresh directory.
set -euo pipefail
out=${1:?Supply a new output directory}
mkdir "$out"
export OPENBLAS_NUM_THREADS=1
cat data/test_{programmatic,llm_natural,llm_hard}.jsonl > "$out/test.jsonl"
gold="$out/test.jsonl"
python comparators/codex.py --gold "$gold" --raw comparators/{programmatic,natural,hard}/luna.ndjson --out "$out/luna.jsonl"
python comparators/nearest.py data/train.jsonl "$gold" "$out/nearest.jsonl" > "$out/timing.json"
python -m src.classical.rules predict --test "$gold" --out "$out/rules.jsonl"
python -m src.classical.tfidf_crf train --train data/train.jsonl --dev data/dev.jsonl --model-dir "$out/model"
python -m src.classical.tfidf_crf predict --test "$gold" --model-dir "$out/model" --out "$out/crf.jsonl"
for model in luna nearest rules crf; do
    python -m src.eval.score --gold "$gold" --pred "$out/$model.jsonl" --out "$out/$model.json"
    if [[ $model != luna ]]; then
        python -m src.eval.compare luna "$model" --gold "$gold" --pred-dir "$out" --out-dir "$out"
        python comparators/compare.py "$gold" "$out/$model.jsonl" "$out/luna.jsonl" > "$out/$model-pairs.json"
    fi
done
