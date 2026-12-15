#!/usr/bin/env bash
# End-to-end classical baselines on the real data: train, predict, score, speed.
set -euo pipefail
cd "$(dirname "$0")"
TEST=(data/test_programmatic.jsonl data/test_llm_natural.jsonl data/test_llm_hard.jsonl)
mkdir -p results/predictions results/metrics results/speed models

# 1. rules baseline (no training)
python3 -m src.classical.rules predict --test "${TEST[@]}" --out results/predictions/rules.jsonl

# 2. TF-IDF + LR clause classifier + CRF location tagger
python3 -m src.classical.tfidf_crf train --train data/train.jsonl --dev data/dev.jsonl --model-dir models/tfidf_crf
python3 -m src.classical.tfidf_crf predict --test "${TEST[@]}" --model-dir models/tfidf_crf --out results/predictions/tfidf_crf.jsonl

# 3. score
for s in rules tfidf_crf; do
  python3 -m src.eval.score --gold "${TEST[@]}" --pred results/predictions/$s.jsonl --out results/metrics/$s.json
done
python3 -m src.eval.compare tfidf_crf rules --gold "${TEST[@]}"

# 4. speed (run alone on the machine for clean numbers)
python3 -m src.bench.speed --system rules --test "${TEST[@]}"
python3 -m src.bench.speed --system tfidf_crf --test "${TEST[@]}" --model-dir models/tfidf_crf
