# Distilled small models and confidence routing

[Acronym map](../docs/acronym-map.md) · Metrics, models and courier shorthand

[Experiment design](../docs/adr/0008-distilled-student.md) · [Split audit](split-audit.md) · Section numbers refer to the [baseline benchmark](benchmark-results.md).

**Question.** Can Sonnet's accuracy be moved into a small CPU model, by labelling unlabelled text with Sonnet and training on it? And how much LLM traffic does a confidence-based fallback need?

## 1. Setup

| Item | Value |
|---|---|
| Transfer set (stand-in for unlabelled traffic) | 3,899 Sonnet-written messages: 3,509 train / 390 dev. Written by 8 generator agents with different style briefs: terse acronyms, chatty Singlish, Malay-heavy, Chinese/Hokkien, multi-stop routes, decoy-heavy, dispatcher/relayed, typos and voice-to-text. After filters: 28 near-duplicates of test messages (character 5-gram Jaccard ≥ 0.8), 10 test-town mentions and 22 exact duplicates were dropped. Codex's independent split audit found 0 transfer/test overlaps. |
| Teacher | Sonnet 5.5 zero-shot, the same canonical prompt and resolver as §2, blinded batches of 250. 0 of 3,899 outputs were invalid. Agent time was about 0.32 s per message. |
| Teacher noise | Teacher vs the generators' own intended labels: exact 0.901, strict F1 0.906, label F1 0.968. Part of the disagreement is generator error (for example "please DO blk 224 first" tagged as a drop-off). |
| Students | `mt5_*`: google/mt5-small seq2seq, pruned to a 24–27k vocabulary (69–71M parameters). Target is `LABEL @ quote ; …` or `NONE`; quotes are resolved like the LLM's. Pieces outside the vocabulary are spelled out as characters (ADR 0008). `distil_tfidf*`: the §2 TF-IDF+LR+CRF pipeline, retrained. |
| Conditions | **A** template gold only (7,500) · **B** gold + teacher-labelled transfer (11,009) · **C** gold + transfer with generator labels (TF-IDF only) |
| Training | AdamW 5e-4, batch 16, 4 epochs, best dev epoch kept, CPU only (4 cores) |

## 2. Accuracy (2,000 test messages)

| System | Condition | Exact match [95% CI] | Strict F1 | Label F1 | Span F1 | FER ↓ | No-show recall | Invalid |
|---|---|---|---|---|---|---|---|---|
| rules | — | 0.568 [0.500, 0.637] | 0.488 | 0.817 | 0.510 | 0.107 | 0.454 | 0 |
| tfidf_crf | A | 0.382 [0.335, 0.434] | 0.451 | 0.633 | 0.614 | 0.511 | 0.912 | 0 |
| distil_tfidf_genlabels | C | 0.552 [0.503, 0.604] | 0.601 | 0.747 | 0.726 | 0.336 | 0.969 | 0 |
| distil_tfidf | B | 0.593 [0.541, 0.649] | 0.625 | 0.783 | 0.724 | 0.265 | 0.921 | 0 |
| mt5_gold | A | 0.645 [0.582, 0.707] | 0.654 | 0.748 | 0.786 | 0.241 | 0.784 | 0.009 |
| **distil_mt5** | **B** | **0.751 [0.698, 0.800]** | **0.739** | **0.844** | **0.839** | **0.133** | 0.828 | 0.001 |
| gpt6_luna_codex | — | 0.895 [0.871, 0.917] | 0.890 | 0.973 | 0.912 | 0.021 | 0.872 | 0 |
| sonnet55_zeroshot | — | 0.977 [0.968, 0.983] | 0.973 | 0.997 | 0.976 | 0.003 | 0.996 | 0.001 |

**Paired differences in exact match** (clustered bootstrap):

| Comparison | Difference [95% CI] | Reads as |
|---|---|---|
| distil_mt5 − mt5_gold | +0.106 [+0.068, +0.150] | effect of Sonnet labels on the seq2seq student |
| distil_tfidf − tfidf_crf | +0.212 [+0.163, +0.263] | effect of Sonnet labels on the classical student |
| distil_tfidf − distil_tfidf_genlabels | +0.041 [+0.008, +0.083] | teacher labels beat the generators' own labels |
| mt5_gold − tfidf_crf | +0.264 [+0.201, +0.327] | architecture effect with the same gold data |
| distil_mt5 − rules | +0.184 [+0.118, +0.250] | |
| distil_mt5 − Luna | −0.144 [−0.197, −0.097] | |
| distil_mt5 − Sonnet | −0.225 [−0.279, −0.176] | |

**By test source (exact match)**

| System | programmatic | llm_natural | llm_hard |
|---|---|---|---|
| rules | 0.517 | 0.570 | 0.666 |
| distil_tfidf | 0.573 | 0.626 | 0.600 |
| mt5_gold | 0.629 | 0.686 | 0.638 |
| distil_mt5 | 0.721 | 0.800 | 0.764 |
| Sonnet 5.5 | 0.996 | 0.948 | 0.966 |

The transfer text is Sonnet-written, like the two LLM test slices, so some of the gain there could be style matching. The programmatic slice was not written by an LLM, uses held-out templates and towns, and gains +0.09 (0.629 → 0.721). So the effect is not only stylistic.

**By phenomenon (exact match, selected)**

| Phenomenon | rules | mt5_gold | distil_mt5 | Sonnet |
|---|---|---|---|---|
| multi_event | 0.252 | 0.417 | 0.460 | 0.954 |
| repeated_label | 0.190 | 0.423 | 0.535 | 0.972 |
| mixed_realis | 0.390 | 0.401 | 0.572 | 0.973 |
| relayed_report | 0.374 | 0.648 | 0.693 | 0.994 |
| malay_hokkien | 0.558 | 0.569 | 0.703 | 0.964 |
| chinese | 0.481 | 0.616 | 0.662 | 0.975 |
| typo | 0.453 | 0.624 | 0.641 | 0.983 |
| acronym | 0.513 | 0.619 | 0.700 | 0.979 |

**False-event rate on decoys**

| Decoy type | rules | distil_tfidf | mt5_gold | distil_mt5 | Sonnet |
|---|---|---|---|---|---|
| request | 0.155 | 0.248 | 0.217 | 0.124 | 0.000 |
| plan | 0.112 | 0.248 | 0.264 | 0.120 | 0.000 |
| question | 0.069 | 0.408 | 0.177 | 0.046 | 0.000 |
| conditional | 0.271 | 0.471 | 0.129 | 0.047 | 0.000 |
| negation | 0.102 | 0.254 | 0.220 | 0.169 | 0.017 |
| failed delivery | 0.170 | 0.415 | 0.617 | 0.468 | 0.011 |
| habitual | 0.103 | 0.379 | 0.500 | 0.276 | 0.000 |
| chit-chat | 0.021 | 0.077 | 0.072 | 0.026 | 0.000 |

Distillation halves the student's false events overall (0.241 → 0.133) and beats the rules on requests, plans, questions and conditionals. Failed deliveries ("recipient not home", which gets no event) and habitual statements are still the student's main weakness; there the rules do better.

## 3. Cascade: student first, Sonnet for low-confidence messages

The student's confidence is the mean token log-probability of its output. Messages are routed to Sonnet lowest-confidence first; invalid student outputs are always routed. The Sonnet answers are the §3 test predictions.

| Share sent to Sonnet | distil_mt5 + Sonnet: exact | strict F1 | FER | mt5_gold + Sonnet: exact | distil_tfidf + Sonnet: exact |
|---|---|---|---|---|---|
| 0% | 0.752 | 0.742 | 0.133 | 0.654 | 0.593 |
| 5% | 0.774 | 0.764 | 0.130 | 0.671 | 0.631 |
| 10% | 0.804 | 0.798 | 0.107 | 0.702 | 0.666 |
| 15% | 0.835 | 0.830 | 0.091 | 0.733 | 0.697 |
| 20% | 0.858 | 0.853 | 0.077 | 0.763 | 0.729 |
| 30% | 0.895 | 0.890 | 0.053 | 0.816 | 0.785 |
| 40% | 0.916 | 0.912 | 0.046 | 0.860 | 0.827 |
| 50% | 0.928 | 0.925 | 0.038 | 0.882 | 0.877 |
| 100% (Sonnet only) | 0.977 | 0.973 | 0.003 | 0.977 | 0.977 |

At 0% the mt5 rows show a small Sonnet share, because invalid outputs are always routed: 0.1% for distil_mt5 and 0.9% for mt5_gold.

**Operating point chosen on dev** (cutoff giving a 20% route rate on transfer-dev plus dev, applied unchanged to test):

| System | Test share routed | Exact | Strict F1 | FER |
|---|---|---|---|---|
| distil_mt5 | 17.0% | **0.847** | 0.841 | 0.081 |
| mt5_gold | 16.4% | 0.741 | — | — |
| distil_tfidf | 23.7% | 0.749 | — | — |

The confidence ranks errors usefully. Routing 30% of messages fixes about half of distil_mt5's remaining errors (0.752 → 0.895), more than the 30% a random choice would fix. A better-distilled student needs less LLM traffic for the same accuracy: at 20% routing, distil_mt5 + Sonnet beats mt5_gold + Sonnet by 0.095.

## 4. Speed and cost (4-core CPU)

| System | Latency, one message (p50 / p95 / p99) | Throughput (batched) | CPU-s per 1k msgs | Model on disk | Training |
|---|---|---|---|---|---|
| rules | 0.06 / 0.15 / 0.21 ms | ≈13,000 msg/s | 0.07 | — | none |
| distil_tfidf | 1.5 / 1.9 / 2.2 ms | ≈6,500 msg/s | 0.15 | 4.2 MB | 26 s |
| mt5_gold | 92 / 278 / 368 ms | ≈48 msg/s (batch 32) | 82 | 293 MB | 19 min |
| distil_mt5 | 76 / 241 / 295 ms | ≈55 msg/s (batch 32) | 72 | 302 MB | 30 min |
| Sonnet 5.5 (§5) | ≈2.6 s in-agent per call; ≈0.3 s per message in batches of 250 | ≈12 msg/s with 4 parallel agents | — | hosted | none |

**Cost per 1,000 messages (estimate, Sonnet prices as in §5.2):**

| Setup | Accuracy (exact) | Estimated $/1k |
|---|---|---|
| Sonnet only | 0.977 | ≈ $0.4 (batched) – $2.3 (per-message calls) |
| distil_mt5 + Sonnet at 17% (dev-chosen) | 0.847 | ≈ $0.07 – $0.39 for Sonnet, plus ~72 CPU-s |
| distil_mt5 + Sonnet at 30% | 0.895 | ≈ $0.12 – $0.69, plus ~72 CPU-s |
| distil_mt5 alone | 0.751 | ≈ $0 marginal (~72 CPU-s) |

There is also a one-off teacher cost: about 3,900 Sonnet-labelled messages, roughly the size of the §3 test run (≈ $1.5–9 at the same rates).

## 5. Caveats specific to distillation

1. **How the transfer text was made.** It is LLM-written, and several generator agents built it from clause banks they wrote themselves (Python scripts that combine 100–200 hand-written templates), rather than writing each line freehand. Real unlabelled traffic would be more varied, and probably easier to learn from per message.
2. **Same family.** Sonnet wrote the transfer text, labelled it and directly wrote half the test messages. The programmatic slice (+0.09) checks transfer to another generation method. See the [Sonnet and Luna comparison by generator](benchmark-results.md#sonnet-vs-luna-by-generator) for the remaining limitations.
3. **One seed, untuned.** Each student was trained once, with one seed and fixed hyperparameters. Run-to-run variance is not measured, and more epochs, a larger transfer set or a bigger student would probably help.
4. **Cascade measured offline.** The cascade reuses Sonnet's batched test predictions. A live cascade adds a second network call to the routed messages' latency.
5. **mt5 speed is CPU, unoptimised.** It is fp32 PyTorch with greedy decoding. ONNX or int8 quantisation would probably cut latency by 2–4× (not measured).

## 6. Takeaway

- **Distillation works here.** Labelling about 3,900 unlabelled messages with Sonnet lifts a CPU seq2seq model from 0.645 to 0.751 exact match, and a classical model from 0.382 to 0.593.
- **Teacher labels beat generator labels.** On the same text, the teacher's labels trained better than the generators' own intended labels (+0.041).
- **The fallback is where the payoff is.** The student serves most traffic, and Sonnet takes the least-confident 17–30%. That reaches 0.85–0.90 exact match while sending 70–83% of messages to no LLM at all.
- **If accuracy above about 0.95 is required,** Sonnet-only is still the answer on this data.


## Reproduce

Run from the repository root. Install the root requirements plus PyTorch, Transformers and SentencePiece for [student training](../run_distill.sh).

```bash
python3 -m src.distill.build_transfer            # needs data/distill/raw/xfer_*.draft.jsonl
python3 -m src.distill.teacher                   # needs results/raw/distill_teacher/outputs/*.jsonl
./run_distill.sh                                 # SKIP_TRAIN=1 reuses models/ ; trains ~50 min on 4 cores otherwise
```
