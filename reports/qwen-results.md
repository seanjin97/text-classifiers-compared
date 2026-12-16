# Small Qwen classifier on CPU

[Acronym map](../docs/acronym-map.md) · Metrics, models and courier shorthand

**Question** — With 500 labelled messages, do frozen Qwen scores improve on character TF-IDF? The target is the set of event types in one message. Location spans and repeated instances of the same label are excluded for every system. See [the full extraction benchmark](benchmark-results.md) for those requirements.

## Results

**Keep rules as the local reference.** Qwen with the logistic layer beat the same-data character baseline by 7.25 percentage points (paired 95% interval +2.39 to +12.43). Rules still led it by 32.75 points. These results apply to this 0.5B checkpoint, prompt and scoring method. Larger and fine-tuned Qwen variants remain untested.

| Model | Exact set | Exact on positives | Exact on multi-label | Micro F1 | False-event rate |
|---|---:|---:|---:|---:|---:|
| Qwen top choice | 42.15% | 41.44% | 0% | .430 | 56.71% |
| Qwen + logistic regression | 46.10% | 23.52% | 0.56% | .345 | 17.60% |
| Character LR, same 500 rows | 38.85% | 3.16% | 0% | .056 | 3.78% |
| Rules | 78.85% | 72.34% | 70.95% | .829 | 10.69% |
| Clause TF-IDF + LR + CRF | 54.85% | 58.56% | 63.13% | .675 | 51.11% |
| GPT-6 Luna | 97.00% | 96.43% | 96.65% | .979 | 2.09% |
| Sonnet 5.5 | 99.65% | 99.59% | 99.44% | .997 | 0.26% |

- Of 2,000 synthetic messages, 1,233 contain events and 179 have multiple distinct labels. Always returning none scores 38.35%.
- The logistic layer suppresses false alarms but gets only 1 of 179 multi-label sets right. Its overall gain over top choice is uncertain (paired 95% interval −3.25 to +11.18 points).
- Warm CPU Qwen inference took 189 ms median and 385 ms p95 (4.73 messages/s). The logistic layer alone added 0.29 ms median. Character LR including vectorization took 0.58 ms median. Timing is specific to a two-CPU allocation on a Xeon Platinum 8573C. No hosted inference was billed. CPU dollar cost is unknown.
- [Scores and intervals](../results/metrics/qwen_labels.json) · [Local timings](../results/speed/qwen_labels.json) · [Frozen scores](../results/raw/qwen/logits.ndjson) · [Benchmark snapshot](https://github.com/seanjin97/text-classifiers-compared/tree/7a0b85c)

## Protocol

- Qwen2.5-0.5B-Instruct, official Q4_K_M, two CPU threads. Cache the fixed guide examples, rewind before each message and read six next-token scores in one pass. No free text generation, hosted service or API payment.
- **Top choice** — Highest score among A, B, C, D, E and N. The letters follow the guide's five labels in order, then none. This version can return at most one label.
- **Qwen + logistic regression** — Subtract N's score from each other score. Fit five independent logistic regressions on these five differences. Accept each label at probability 0.5. Qwen weights stay frozen.
- **Character baseline** — Same 500 development messages, same logistic regression, character 2–5 gram TF-IDF features. Both fitted models use the development split as training data. There is no additional threshold tuning.
- **Existing models** — Read committed predictions from the same test IDs. These are context for comparison. Their training data, prompts and compute differ.
- Evaluate once on 2,000 synthetic messages. Invalid outputs miss exact match and add an invalid prediction to micro F1. False-event rate counts negative messages assigned any real label. Macro F1 averages the five real labels.
- Pair predictions by message. Resample groups 1,000 times with seed 0. Keep each programmatic template and hard contrast group together. Resample natural messages individually.

## Reproduce

Run from the repository root with Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. Replaying scores needs no model download.

```sh
python -m unittest tests.test_qwen
OPENBLAS_NUM_THREADS=1 python -m src.eval.qwen
OPENBLAS_NUM_THREADS=1 python -m src.bench.qwen
```

To regenerate the frozen scores, install llama-cpp-python 0.3.38 with CPU support. The binding version matters because the script reads llama.cpp's current logits buffer directly.

```sh
curl -fL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf -o /tmp/qwen.gguf
echo '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  /tmp/qwen.gguf' | sha256sum -c -
python -m src.llm.qwen /tmp/qwen.gguf /tmp/new-logits.ndjson
```

Each row contains the message ID, six raw scores in ABCDEN order and elapsed milliseconds. Inference timing includes message tokenization and score retrieval. It excludes model load, fixed prompt setup, fitting and file I/O. Compare predictions across machines since timings and floating point scores vary.
