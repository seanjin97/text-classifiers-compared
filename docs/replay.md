# Benchmark replay

Run from the repository root with Python 3.12. The full test suite also needs PyTorch, Transformers and SentencePiece. Use fresh output directories. The first commands score frozen outputs without training or external inference.

```bash
python -m pip install -r requirements.txt
python -m unittest tests.test_baselines tests.test_qwen tests.test_split_audit
python -m src.eval.score --gold data/test_*.jsonl --pred results/predictions/gpt6_luna_codex.jsonl --out /tmp/luna-score.json
python -m src.eval.compare sonnet55_zeroshot gpt6_luna_codex --out-dir /tmp/paired
bash scripts/replay.sh /tmp/new-hard hard
```

- [Extraction report](../reports/benchmark-results.md) · [distillation](../reports/distillation-results.md) · [Qwen label sets](../reports/qwen-results.md) · [pilot](../reports/codex-pilot.md).
- Use `natural` instead of `hard` for natural chat. The hard run includes the 166 contrast groups.
- Predictions use one JSON object per message with ID, events, original Unicode offsets and validity. The pairs diagnostic reports B minus A. The shared bootstrap comparison reports A minus B.
- [Summary](../results/summary.json) is generated from per-system extraction metrics and speeds. Run `python -m src.eval.summarize` to rebuild it. Qwen uses a different target and stays separate.

## Local training and replay

```bash
bash scripts/benchmark.sh /tmp/new-run
python -m src.eval.pairs /tmp/new-run/test.jsonl /tmp/new-run/luna.jsonl results/predictions/sonnet55_zeroshot.jsonl
python -m src.bench.guide_check
```

The script resolves frozen Luna batches, runs rules, fits character 1-NN and clause LR/CRF, then scores all four systems. Keep the fitted index private because it contains training messages. See [run_classical.sh](../run_classical.sh) for the canonical training and speed harness. Regenerate synthetic splits only in a disposable checkout with `python datagen/generate.py`.


- [Data and code snapshot](https://github.com/seanjin97/text-classifiers-compared/tree/28c5872). Used Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0, sklearn-crfsuite 0.5.0 and python-crfsuite 0.9.12. These differ from some root pins.
- From the repository root run `bash scripts/benchmark.sh /tmp/new-run` with a fresh directory. For contrast groups use `bash scripts/replay.sh /tmp/new-hard hard`. Frozen Luna predictions need no network access. The replay reproduced all four prediction files byte for byte.
- Trained locally on 7,500 rows. LR/CRF used 500 dev rows. Luna had only the guide and blinded IDs/text. No test-time training. All 2,000 outputs passed quote resolution.
- [Pilot](../reports/codex-pilot.md) figures are excluded. Fresh Luna agents ran in waves of up to six. Some agents returned no predictions. Retried those on smaller batches. Actual successful job sizes were 50, 100 and 250. Instructions varied slightly in formatting and timing requests.
- Restored omitted leading zeros in natural IDs 0151–0200 after confirming matching prefix, numeric ID and order. Event predictions were unchanged.

## Optional Claude Code run

This uses an authenticated Claude Code installation and incurs charges. Set TEST to a JSONL input file and SONNET_MODEL_ID to a verified model ID.

```sh
python -m src.llm.sonnet "$TEST" sonnet.jsonl --model "$SONNET_MODEL_ID" --batch 250 > agent-timing.jsonl
```

- Runs the custom Claude Code agent as the session agent with tools disabled, in an empty directory. Batches run sequentially. This fallback differs from the parallel subagents in ADR 0006.
- The launcher checks returned model identity. No automatic model fallback. Test with one row first. Agent UX and model ID support are unverified here.
- Sum reported USD and divide by total messages / 1,000. Missing cost means unknown. Run separate one-row inputs for cold agent latency. Keep agent startup separate from local inference and API latency.
- A malformed batch or mismatched ID set invalidates the batch. Unknown labels and unresolved quotes invalidate the affected message. Check output completeness after interrupted runs.

## Local check on published examples

- `src.bench.guide_check` holds out each of 33 [guide](../docs/labeling-guidelines.md) messages in turn and trains on the other 32.
- Nearest neighbour matched **9/33** exactly, including **2/16** event-bearing messages. It invented events on **10/17** negatives. Always predicting no events would match **17/33**, including **0/16** positives.
- This tiny check exercises the pipeline. The guide appears in the LLM prompt, so exclude these scores from any cross-model ranking. The script's second line tests timing on a separate alternating split.
- [Full results and replay](../reports/benchmark-results.md) cover the separate 2,000-row test set.
