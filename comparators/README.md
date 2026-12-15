# Independent benchmark comparators

[Local Qwen classification results](qwen/README.md) · 2,000 test messages, label sets only.

[**Full results · 2,000 messages**](results.md)

**Primary LLM comparator** — [GPT-6 Luna pilot and full run protocol](pilot/README.md). Replace "$SONNET" below with the resolved Luna path for the primary comparison. Sonnet is optional and independently owned.
Use the same train and test JSONL as [ADR 0004](../docs/adr/0004-synthetic-benchmark-data.md). Run from this directory with Python 3.12. The local model uses scikit-learn 1.8.0 and NumPy 2.3.5.

```sh
python -m unittest
python guide_check.py
TRAIN=../data/train.jsonl
TEST=$(mktemp)
cat ../data/test_{programmatic,llm_natural,llm_hard}.jsonl > "$TEST"
SONNET=../results/predictions/sonnet55_zeroshot.jsonl
python nearest.py "$TRAIN" "$TEST" nearest.jsonl > nearest-timing.json
python compare.py "$TEST" nearest.jsonl "$CLASSICAL" > vs-classical.json
python compare.py "$TEST" nearest.jsonl "$SONNET" > vs-sonnet.json
python compare.py "$TEST" "$CLASSICAL" "$SONNET" > classical-vs-sonnet.json
```

- Set TRAIN and TEST to shared split paths. CLASSICAL and SONNET point to the other agent's prediction files. Use fresh output paths.
- Predictions need one `{"id": ..., "events": [...]}` per line with original Unicode offsets. Invalid outputs use `events: []` and `valid: false`. Missing IDs count as invalid. Duplicate IDs and unexpected IDs stop the comparison.
- A and B follow command order. Positive delta means B won more messages. Inspect A-only and B-only wins before proposing routing. Location-only errors have the right label counts but wrong pairings or spans.
- Compare overall, positives, negatives, multi-event messages and each source. Use the [shared scorer](../docs/adr/0007-metrics-and-speed.md) for F1 and clustered confidence intervals.
- Local timing covers vectorisation, retrieval and span transfer after 50 warmups. Batch size 64. Excludes file I/O. The index contains training messages. Keep it private.

## Sonnet 5.5

Prefer the canonical agent predictions. For a fresh run with authenticated Claude Code and an explicit, verified Sonnet 5.5 model ID, use the following command. It sends test text and IDs to Claude and incurs usage charges.

```sh
python sonnet.py "$TEST" sonnet.jsonl --model "$SONNET_MODEL_ID" --batch 250 > agent-timing.jsonl
```

- Runs the custom Claude Code agent as the session agent with tools disabled, in an empty directory. Batches run sequentially. This fallback differs from the parallel subagents in ADR 0006.
- The launcher checks returned model identity. No automatic model fallback. Test with one row first. Agent UX and model ID support are unverified here.
- Sum reported USD and divide by total messages / 1,000. Missing cost means unknown. Run separate one-row inputs for cold agent latency. Keep agent startup separate from local inference and API latency.
- A malformed batch or mismatched ID set invalidates the batch. Unknown labels and unresolved quotes invalidate the affected message. Check output completeness after interrupted runs.

## Local check on published examples

- `guide_check.py` holds out each of 33 [guide](../docs/labeling-guidelines.md) messages in turn and trains on the other 32.
- Nearest neighbour matched **9/33** exactly, including **2/16** event-bearing messages. It invented events on **10/17** negatives. Always predicting no events would match **17/33**, including **0/16** positives.
- This tiny check exercises the pipeline. The guide appears in the LLM prompt, so exclude these scores from any cross-model ranking. The script's second line tests timing on a separate alternating split.
- [Full results and replay](results.md) cover the separate 2,000-row test set.
