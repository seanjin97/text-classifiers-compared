# 0008 · Distilled small model: LLM-labelled transfer set, CPU students, confidence cascade

**Accepted** (2026-12-16) · Runs the "distil, then route" path from [ADR 0002](0002-model-routing.md) · Results go in `reports/distillation-results.md`

- **Context**: Sonnet 5.5 zero-shot gets 0.977 exact match and the best classical system 0.568 (`reports/benchmark-results.md`). The trained classical model fails mainly because it saw too few phrasings: 0.83 exact match on familiar template families, 0.32 on new ones. Distillation tests whether LLM labels on varied unlabelled text close that gap while keeping CPU cost and latency.

- **Decision**:
  - **Transfer set (stand-in for unlabelled traffic).** 4,000 new Sonnet-written messages, written by 8 parallel generator agents with 8 different style briefs.
    - The agents never see `data/`, `results/` or the test-slice prompts.
    - They must avoid the programmatic test towns (`datagen/locations.py` `TEST_TOWNS`).
    - Each agent also writes its intended labels ("generator labels"). These are used only to measure teacher noise, never for training the main student.
    - Filters: drop records that fail validation; drop near-duplicates of any test message (normalised exact match, or character 5-gram Jaccard ≥ 0.8); drop records that mention a test town.
    - Split: 90% train, 10% dev (dev is used for early stopping, thresholds and the cascade operating point).
    - Files: `data/distill/transfer_{train,dev}.jsonl` (generator labels) and `data/distill/transfer_{train,dev}_teacher.jsonl` (teacher labels).
    - **How the text was actually produced:** several generator agents wrote Python scripts that combine clause banks they had written themselves (100–200 hand-written templates with location and decoration variation), rather than writing each line freehand. The text is still LLM-authored and independent of the programmatic generator's templates. It is less varied than freehand chat, and `results/distill/transfer_stats.json` reports distinct skeletons per shard.
    - **mT5 speed:** the mT5 vocabulary is pruned to the pieces in the training data plus all single-character pieces, and batches use dynamic padding. A naive training step takes about 2.4 s at batch size 16 on 4 cores.
    - **Change during implementation:** mapping pieces outside the pruned vocabulary to unk broke location copying: 329 of 2,000 `mt5_gold` test outputs were invalid, because test-town pieces became unk and the model invented place names. Unseen pieces are now spelled as single-character pieces (`Codec` in `src/distill/mt5_student.py`). During training, 15% of multi-character pieces are also spelled out, consistently between source and target, and the choice is redrawn each epoch. Aborted runs are kept as `results/distill/logs/*_v0_*` and `*_v1_*`.
  - **Teacher.** Sonnet 5.5 zero-shot, the canonical prompt `src/llm/prompt.md` and resolver, blinded batches of 250. Unresolvable outputs are dropped from training.
  - **Students** (CPU only):
    - `distil_mt5`: `google/mt5-small` seq2seq (300M parameters, multilingual vocabulary, so Chinese characters survive). Target string is `LABEL @ location quote ; …` or `NONE`. Quotes are resolved with the same resolver as the teacher. Greedy decoding.
    - `distil_tfidf`: the existing TF-IDF + logistic regression + CRF pipeline retrained on the same data. Teacher events have no evidence clause, so each event is aligned to the clause containing its location quote. Null-location events go to the first unassigned clause. If alignment is ambiguous, the whole message is one clause.
  - **Training-data conditions** (ablations):
    - A: programmatic gold only (7,500), to isolate the architecture effect.
    - B: programmatic gold + teacher-labelled transfer. This is the main distilled system.
    - C: programmatic gold + transfer with generator labels (`distil_tfidf` only), to measure the label-noise effect.
  - **Cascade.** Student confidence:
    - mt5: mean token log-probability of the generated sequence.
    - tfidf: the smallest margin between any clause's label probability and its threshold.
    - The least-confident messages are routed to Sonnet, using the existing test predictions.
    - Reported as accuracy against % routed (0–50%), plus one operating point chosen on transfer-dev at a 20% route rate.
    - Cost = routed share × Sonnet cost.
  - **Speed.** Same harness conventions as ADR 0007: batch-1 p50/p95, batched throughput, training time, model size, on the same 4-core CPU.

- **Trade-offs and caveats**:
  - Transfer text and two test slices are both Sonnet-written, so the student gets a same-style advantage on `llm_natural` and `llm_hard`. The programmatic test slice, with held-out templates and towns, is the clean read.
  - Generator labels come from the same model family as the teacher, so the teacher's measured noise is a lower bound.
  - Real deployment would distil on real unlabelled traffic, which is not available here.
  - mt5-small was chosen over flan-t5-small because flan-t5-small's vocabulary maps Chinese characters to unknown tokens.
