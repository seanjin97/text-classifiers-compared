# Codex vs CPU classifiers · 2,000 held-out synthetic messages

**Use Luna as the Codex reference and rules as the CPU reference.** Improve location extraction next. Of Luna's 209 misses, 124 had the correct label counts and wrong locations. Test span boundaries and event attachment separately on new development examples.

| Model | Exact | Exact on positives | Label F1 | Strict F1 | False-event rate | No-show recall |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna, low | 89.55% | 84.35% | .973 | .890 | 2.09% | 87.22% |
| Rules | 56.75% | 36.50% | .817 | .488 | 10.69% | 45.37% |
| Clause TF-IDF + LR + CRF | 38.15% | 31.47% | .633 | .451 | 51.11% | 91.19% |
| Character TF-IDF 1-NN | 23.05% | 9.65% | .456 | .111 | 55.41% | 55.51% |

- Exact requires every label and span, including repeats. Strict F1 scores individual label–span pairs. No-show recall ignores spans.
- Luna corrected 722 rules misses. Rules corrected 66 Luna misses. The exact-match gain was **32.8 points** (paired 95% interval 26.2–39.5, 1,000 resamples with the shared scorer).
- Among 767 negatives, Luna invented 16 events at message level, rules 82. LR/CRF recovered more no-shows but triggered on 392 negatives. Check threshold transfer on new templates before using it.
- This scorecard describes these implementations and synthetic distributions. Validate on independent driver messages before automating status changes.

## Exact match by source

| Source | n | Luna | Rules | LR/CRF | 1-NN |
|---|---:|---:|---:|---:|---:|
| Unseen templates | 1,000 | 89.7% | 51.7% | 32.3% | 19.9% |
| Sonnet-written natural chat | 500 | 86.2% | 57.0% | 44.8% | 32.2% |
| Sonnet-written hard contrasts | 500 | 92.6% | 66.6% | 43.2% | 20.2% |

- Luna got every member right in 135/166 contrast groups, rules in 51/166. Resampling whole groups gives a 95% interval of +21.4 to +30.6 points for Luna's message-level gain on this slice.
- The shared scorer groups programmatic templates but resamples Sonnet-written messages individually. It can understate uncertainty when related messages move together.

## Independent Sonnet comparison

[Inference settings and evidence](../docs/inference-config.md) · Sonnet effort was unrecorded. Luna used low effort.

- [Sonnet 5.5](../reports/benchmark-results.md) matched 1,953/2,000 messages (97.65%). It won 171 cases and Luna won 9. The paired advantage was 8.10 points (95% interval 5.91–10.26).
- On 302 multi-event messages, Sonnet got 288 right and Luna got 245. Test repeated events and location attachment first.
- Sonnet reached 99.6% on programmatic, 94.8% on natural and 96.6% on hard inputs. The latter two sets share its model family. Different agent instructions, batch sizes and tool access also limit attribution.
- Reproduce after the full replay with `python comparators/compare.py /tmp/new-run/test.jsonl /tmp/new-run/luna.jsonl results/predictions/sonnet55_zeroshot.jsonl`.

## Speed and cost

- 1-NN fit in 0.56 s. Warm batch-one p50/p95/p99 were 0.71/1.07/1.50 ms. Batch 64 reached 2,488 messages/s. CPU time was 0.75 s per 1,000. Serialized size was 13.9 MB.
- Five independent Luna probes took 5.19, 4.34, 5.82, 4.69 and 6.17 s from reading instructions through first write. One initial probe failed to write and was repeated. Four timed 100-message programmatic jobs took 54.7–59.5 s each.
- Agent times include tools and exclude launch. Mixed batch sizes, retries and incomplete timestamps prevent a reliable total throughput estimate. Direct API latency and dollar costs remain unknown.

## Replay

- [Data and code snapshot](https://github.com/seanjin97/text-classifiers-compared/tree/28c5872). Used Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0, sklearn-crfsuite 0.5.0 and python-crfsuite 0.9.12. These differ from some root pins.
- From the repository root run `bash comparators/benchmark.sh /tmp/new-run` with a fresh directory. For contrast groups use `bash comparators/replay.sh /tmp/new-hard hard`. Frozen Luna predictions need no network access. The replay reproduced all four prediction files byte for byte.
- Trained locally on 7,500 rows. LR/CRF used 500 dev rows. Luna had only the guide and blinded IDs/text. No test-time training. All 2,000 outputs passed quote resolution.
- [Pilot](pilot/README.md) figures are excluded. Fresh Luna agents ran in waves of up to six. Some agents returned no predictions. Retried those on smaller batches. Actual successful job sizes were 50, 100 and 250. Instructions varied slightly in formatting and timing requests.
- Restored omitted leading zeros in natural IDs 0151–0200 after confirming matching prefix, numeric ID and order. Event predictions were unchanged.
