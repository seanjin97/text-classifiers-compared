#!/usr/bin/env bash
# ADR 0008 pipeline: students, scoring, speed, cascade.  Run after the teacher outputs exist in
# results/raw/distill_teacher/outputs/.  Optional first step:  BUILD=1 ./run_distill.sh
# (rebuilds the transfer set from data/distill/raw/xfer_*.draft.jsonl; it reshuffles, so only do it
#  before the teacher batches are produced).  SKIP_TRAIN=1 reuses existing models in models/.
set -euo pipefail
cd "$(dirname "$0")"
TEST=(data/test_programmatic.jsonl data/test_llm_natural.jsonl data/test_llm_hard.jsonl)
SONNET=results/predictions/sonnet55_zeroshot.jsonl
mkdir -p results/predictions results/metrics results/speed results/distill/logs models

if [[ "${BUILD:-0}" == "1" ]]; then
  python3 -m src.distill.build_transfer
fi

# teacher outputs -> gold-format teacher training files + teacher-vs-generator noise
python3 -m src.distill.teacher

DEV_A=(data/dev.jsonl)
DEV_B=(data/dev.jsonl data/distill/transfer_dev_teacher.jsonl)

# usage: finish SYSTEM KIND CASCADE_DEV_FILES...
finish() {
  local s=$1 kind=$2; shift 2
  local dev=("$@")
  if [[ $kind == mt5 ]]; then
    python3 -m src.distill.mt5_student predict --test "${TEST[@]}" --model-dir models/$s --out results/predictions/$s.jsonl
    python3 -m src.distill.mt5_student predict --test "${dev[@]}" --model-dir models/$s --out results/predictions/${s}_dev.jsonl
  else
    python3 -m src.classical.tfidf_crf predict --test "${TEST[@]}" --model-dir models/$s --out results/predictions/$s.jsonl --with-confidence
    python3 -m src.classical.tfidf_crf predict --test "${dev[@]}" --model-dir models/$s --out results/predictions/${s}_dev.jsonl --with-confidence
  fi
  python3 -m src.eval.score --gold "${TEST[@]}" --pred results/predictions/$s.jsonl --out results/metrics/$s.json
  python3 -m src.distill.cascade --system $s --gold "${TEST[@]}" --pred results/predictions/$s.jsonl \
      --sonnet $SONNET --dev-gold "${dev[@]}" --dev-pred results/predictions/${s}_dev.jsonl
}

train_mt5() { [[ "${SKIP_TRAIN:-0}" == "1" ]] || python3 -m src.distill.mt5_student train --train "${@:2}" --model-dir models/$1; }
train_tfidf() { [[ "${SKIP_TRAIN:-0}" == "1" ]] || python3 -m src.classical.tfidf_crf train --train "${@:2}" --model-dir models/$1; }

# A: gold only (architecture effect)
train_mt5 mt5_gold data/train.jsonl --dev "${DEV_A[@]}"
# B: gold + teacher-labelled transfer (main distilled systems)
train_mt5 distil_mt5 data/train.jsonl data/distill/transfer_train_teacher.jsonl --dev "${DEV_B[@]}"
train_tfidf distil_tfidf data/train.jsonl data/distill/transfer_train_teacher.jsonl --dev "${DEV_B[@]}"
# C: gold + transfer with generator labels (tfidf only; label-noise effect)
train_tfidf distil_tfidf_genlabels data/train.jsonl data/distill/transfer_train.jsonl --dev data/dev.jsonl data/distill/transfer_dev.jsonl

finish mt5_gold mt5 "${DEV_A[@]}"
finish distil_mt5 mt5 "${DEV_B[@]}"
finish distil_tfidf tfidf "${DEV_B[@]}"
finish distil_tfidf_genlabels tfidf "${DEV_B[@]}"

# speed (run alone on the machine): mt5 batch-1 latency over 200 messages, batch-32 throughput
for s in mt5_gold distil_mt5; do
  python3 -m src.bench.speed --system $s --test "${TEST[@]}" --latency-n 200 --batch-size 32
done
for s in distil_tfidf distil_tfidf_genlabels; do
  python3 -m src.bench.speed --system $s --test "${TEST[@]}"
done
