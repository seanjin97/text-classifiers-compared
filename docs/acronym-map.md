# Acronym map

**pp means percentage points.** In the [benchmark](../reports/benchmark-results.md#sonnet-vs-luna-by-generator), Sonnet matched 97.65% of messages and Luna matched 89.55%.

- **Absolute gap** — 97.65% − 89.55% = **8.10 pp**. That is 162 more exact matches across 2,000 messages.
- **Relative increase** — 8.10 ÷ 89.55 × 100 ≈ **9.05%**, using Luna as the baseline.
- **Decimal scores** — A difference of 0.081 on a 0–1 accuracy scale equals 8.10 pp.

[Metrics](#metrics) · [Speed and cost](#speed-and-cost) · [Models](#models) · [Experiment terms](#experiment-terms) · [Courier chat](#courier-chat) · [Software](#software)

## Metrics

| Term | Meaning in this repository |
|---|---|
| pp | Percentage points. Subtract two percentages to compare rates. |
| CI | Confidence interval. A 95% CI describes sampling uncertainty under the benchmark’s resampling method. It does not account for synthetic-data bias. |
| Δ | Difference. Check the subtraction order. Sonnet − Luna uses Luna as the reference. |
| ↑ / ↓ | Higher / lower values are preferred. |
| n | Number of observations. Check whether the table counts messages, events or groups. |
| TP / FP / FN / TN | True positive, false positive, false negative, true negative. For a label, these mean correctly detected, incorrectly detected, missed and correctly absent. |
| P / R | Precision and recall. Precision is the fraction of predictions that were correct. Recall is the fraction of actual cases found. |
| F1 | Harmonic mean of precision and recall. A score of 1 is perfect. |
| Micro / macro F1 | Micro pools counts before scoring. Macro averages the F1 scores of individual labels equally. |
| Strict / label-only / span F1 | Strict matches event type and location together. Label-only ignores location. Span F1 evaluates extracted locations separately. |
| FER | False-event rate. Among messages with no reportable event, the fraction that triggered an event or returned invalid output. The [scorer](../src/eval/score.py) also reports a valid-only rate. |
| FPR | False-positive rate, FP ÷ (FP + TN). Often calculated separately for each label. |
| Exact match | The full extraction benchmark requires every event and location, including repeats. The [Qwen comparison](../reports/qwen-results.md) checks distinct label sets only. |
| AUC / AUROC | Area under a curve / area under the receiver operating characteristic curve. AUROC measures how well scores rank positives above negatives. |
| PR-AUC | Area under the precision–recall curve. Useful for rare labels. |
| ECE | Expected calibration error. Measures how closely predicted confidence agrees with observed accuracy. |

## Speed and cost

| Term | Meaning |
|---|---|
| p50 / p95 / p99 | 50th, 95th and 99th percentiles. A p95 of 241 ms means roughly 95% of measured calls finished within 241 milliseconds. |
| ms / s | Milliseconds / seconds. 1,000 ms = 1 s. |
| msg/s | Messages processed per second. Batch size and concurrency affect this rate. |
| CPU / GPU | Central processing unit / graphics processing unit. |
| CPU-s per 1k msgs | CPU seconds consumed per 1,000 messages. Several cores can consume CPU time simultaneously. |
| TTFT | Time to first token. A complete JSON response can take longer. |
| USD / 1k messages | US dollars per 1,000 messages. Check whether a figure is measured or estimated. |
| MTok | One million model tokens. Input and output tokens may have different prices. |
| MB / GB / MiB | Megabytes, gigabytes and mebibytes. 1 MB = 1,000,000 bytes. 1 MiB = 1,048,576 bytes. |

## Models

| Term | Meaning or role |
|---|---|
| AI / ML / NLP | Artificial intelligence / machine learning / natural language processing. |
| LM / LLM | Language model / large language model. |
| GPT | Generative pre-trained transformer. Luna is the GPT-6 variant used here. Sonnet and Qwen are also model names. |
| TF-IDF | Term frequency–inverse document frequency. Weights text features by their frequency in a message and rarity across messages. |
| LR | Logistic regression in the classifier tables. In training logs, `lr` can mean learning rate. |
| CRF | Conditional random field. Tags sequences of tokens to extract locations. |
| BIO | Beginning, inside, outside. Marks each token’s position relative to a location span. |
| 1-NN / k-NN | One nearest neighbour / k nearest neighbours. The retrieval baseline uses the most similar training message. |
| SVM / NB | Support vector machine / naïve Bayes. Classical classifiers discussed in the review. |
| NER / IE | Named entity recognition / information extraction. Finding a location is an example of NER. |
| NLI | Natural language inference. Tests whether one text supports, contradicts or is neutral toward another. |
| BERT | Bidirectional Encoder Representations from Transformers. |
| T5 / mT5 | Text-to-Text Transfer Transformer / multilingual T5. The student generates event labels and location quotes. |
| LoRA | Low-rank adaptation. A way to fine-tune a model by training a small set of additional weights. |
| OOV / UNK | Out of vocabulary / unknown token. Relevant to [copying unfamiliar place names](preprocessing.md). |
| 0.5B / Q4_K_M | About half a billion model parameters / the mixed 4-bit quantisation preset used for Qwen. |
| GGUF / ONNX | A model file format used by llama.cpp / Open Neural Network Exchange, a portable model representation. |

## Experiment terms

| Term | Meaning |
|---|---|
| Dev | Development split used to choose settings before testing. |
| Gold | Reference annotations used for scoring. Here they are synthetic. |
| Teacher / student | The teacher supplies training labels. The student learns to predict events from those examples. |
| A / B / C | In the [distillation report](../reports/distillation-results.md), A uses template gold only. B adds teacher-labelled messages. C adds generator-labelled messages instead. |
| Cascade | The local model handles a message first. Selected messages go to the larger model. |
| Coverage / escalation | Share handled locally / share sent to the fallback model. Routing 17% leaves 83% local. |

## Courier chat

These are [project-specific readings](labeling-guidelines.md). A cue alone does not establish that an event happened.

| Shorthand | Meaning in context |
|---|---|
| PO / PU / P/U | Pickup. `PO liao` reports collection. `pls PO` requests it. |
| DO / D/O / DP | Drop-off or delivery. The benchmark treats DP as a typo for DO. |
| RTS | Return to sender. `if no one then RTS` is conditional. |
| ETA / OTW | Estimated time of arrival / on the way. Neither confirms completion. |
| pls / tmr / cust / pcs | Please / tomorrow / customer / pieces. |
| blk / st / rd / ave | Block / street / road / avenue. Preserve original address spelling in predictions. |
| AMK / MRT / PIE | Ang Mo Kio / Mass Rapid Transit / Pan Island Expressway in Singapore. |

## Software

| Term | Meaning |
|---|---|
| ADR | Architecture decision record. See [project decisions](adr/). |
| API / HTTP | Application programming interface / Hypertext Transfer Protocol. The [worker](sonnet-worker.md) accepts HTTP requests. |
| JSON / JSONL / NDJSON | JavaScript Object Notation / JSON Lines / newline-delimited JSON. The latter two store one JSON value per line. |
| ID | Identifier. Message IDs align predictions with the same test examples. |
| CLI | Command-line interface. |
| IAM | Identity and access management. Controls who can invoke a service or read a secret. |
