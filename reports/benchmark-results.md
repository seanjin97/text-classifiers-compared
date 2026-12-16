# Benchmark results: classical classifiers vs Sonnet 5.5 on Singlish parcel event reports

Status: first full run plus the distillation experiment (§9), 2026-12-16. All numbers below can be reproduced from files in this repository (`results/`). Decisions behind the setup are in `docs/adr/0004`–`0008`.

## 1. Question and short answer

**Question.** For driver chat messages written in Singlish (acronyms, typos, Malay/Hokkien words, Chinese characters), how do cheap classical systems compare with a modern LLM? The task is to turn each message into `{"events":[{"label","location"}]}`, counting actual event reports only and ignoring requests, plans, questions and similar decoys.

**Short answer.**

- **Accuracy:** Sonnet 5.5 zero-shot, with no training data, gets **0.977 exact match** across 2,000 held-out test messages. The best classical system gets **0.568**, and that is the hand-written rules, not the trained classifier.
- **Speed and cost:** the classical systems are about **1,000–10,000× faster per message** and cost nearly nothing to run.
- **The main finding about the trained classifier:** TF-IDF + logistic regression + CRF scores 0.83 when it is tested on phrasings it saw in training. On new phrasings it drops to 0.32. Its biggest weakness is that it tags requests and plans as events: on decoy messages it outputs a false event about half the time (false-event rate 0.51). Sonnet's false-event rate is 0.003.
- **Distillation (§9):** a CPU mt5-small model trained on Sonnet-labelled messages reaches **0.751** exact match at about 76 ms per message, with no API cost. That is +0.106 over the same model without Sonnet labels and +0.18 over the rules. Sending its least-confident 17% of messages to Sonnet gives **0.847**, and sending 30% gives 0.895, which is GPT-6 Luna's level.

## 2. Setup

| Item | Value |
|---|---|
| Labels | PICKED_UP, DROPPED_OFF, NOT_PICKED_UP_NO_SHOW, MISSING_NOT_FOUND, RETURNED_CANCELLED (`docs/labeling-guidelines.md`) |
| Output | Zero or more events per message, each with an optional location span in code points |
| Train / dev | 7,500 / 500 programmatic messages (template families A / B) |
| Test (2,000) | 1,000 programmatic (held-out template families and towns); 500 Sonnet-written natural chat; 500 Sonnet-written hard contrast sets (166 groups) |
| Leakage checks | 0 shared template ids, locations or texts between splits |
| Hardware (classical) | 4-core Intel Xeon, CPU only, single process |

**Systems**

[Inference settings for Sonnet and Luna](../docs/inference-config.md) include effort, thinking controls, prompts, actual batch sizes and unrecorded parameters.

| System | What it is | Training |
|---|---|---|
| `rules` | Clause splitter, lexicons for acronyms (PO/DO/DP…), realis cue words (pls, can, will, if, tmr…), regex location grabber | none |
| `tfidf_crf` | Clause-level TF-IDF (word 1–2 + char_wb 3–5), one-vs-rest logistic regression with per-label thresholds tuned on dev, plus a BIO CRF location tagger (sklearn-crfsuite) | 8.7 s on 12,031 clauses |
| `tfidf_crf_t05` | Same, but every threshold fixed at 0.5 (sensitivity ablation) | same |
| `sonnet55_zeroshot` | Sonnet 5.5, zero-shot prompt (`src/llm/prompt.md`), blinded inputs (id + text), batches of 250. The model quotes each location verbatim and the quote is resolved to offsets (`src/llm/resolve.py`) | none |

**Metrics (ADR 0007)**

- *Exact match:* the predicted multiset of (label, span) equals gold.
- *Strict, lenient and label-only event F1:* strict needs the exact span; lenient accepts an overlapping span; label-only ignores the span.
- *Span F1.*
- *False-event rate (FER):* the share of decoy-only messages where the system output any event.
- *No-show recall.*
- *Confidence intervals:* 95% bootstrap CIs, resampled by template / contrast group so that near-duplicate messages do not narrow them.

## 3. Accuracy

### 3.1 Overall (2,000 test messages)

| System | Exact match [95% CI] | Strict F1 | Lenient F1 | Label F1 | Span F1 | FER ↓ | No-show recall | Invalid |
|---|---|---|---|---|---|---|---|---|
| rules | 0.568 [0.500, 0.637] | 0.488 | 0.610 | 0.817 | 0.510 | 0.107 | 0.454 | 0 |
| tfidf_crf | 0.382 [0.335, 0.434] | 0.451 | 0.484 | 0.633 | 0.614 | 0.511 | 0.912 | 0 |
| tfidf_crf_t05 | 0.395 [0.339, 0.454] | 0.456 | 0.488 | 0.632 | 0.604 | 0.480 | 0.969 | 0 |
| **sonnet55_zeroshot** | **0.977 [0.968, 0.983]** | **0.973** | **0.984** | **0.997** | **0.976** | **0.003** | **0.996** | 0.001 |
| gpt6_luna_codex † | 0.895 [0.871, 0.917] | 0.890 | 0.915 | 0.973 | 0.912 | 0.021 | 0.872 | 0 |

† Independent cross-check by the parallel Codex agent: GPT-6 Luna, low effort, its own blinded zero-shot runner (`comparators/`). The predictions were converted with Codex's own `comparators/codex.py` and scored with the shared scorer (`results/predictions/gpt6_luna_codex.jsonl`). Claude Code did not run or change it.

**Paired differences** in exact match (clustered bootstrap, `results/metrics/compare_*.json`):

| Comparison | Exact-match difference [95% CI] |
|---|---|
| Sonnet − rules | +0.409 [+0.339, +0.476] |
| Sonnet − tfidf_crf | +0.595 [+0.541, +0.641] |
| tfidf_crf − rules | −0.186 [−0.243, −0.134] |
| Luna − rules | +0.328 [+0.262, +0.395] |
| Sonnet − Luna | +0.081 [+0.059, +0.103] |

None of the CIs include zero.

### 3.2 By test source (exact match)

| System | programmatic | llm_natural | llm_hard |
|---|---|---|---|
| rules | 0.517 | 0.570 | 0.666 |
| tfidf_crf | 0.323 | 0.448 | 0.432 |
| sonnet55_zeroshot | 0.996 | 0.948 | 0.966 |
| gpt6_luna_codex | 0.897 | 0.862 | 0.926 |

Sonnet scores highest on the programmatic slice (0.996). That slice was not written by an LLM, so the LLM-vs-LLM bias in §6 cannot explain its lead. Luna is from another model family and played no part in writing the test data. It also ranks far above both classical systems on every slice. That suggests the LLM-versus-classical gap is not an artefact of Sonnet grading Sonnet-written text. The Sonnet−Luna gap (+0.08) is the part that same-family bias could inflate, so read it with more caution.

### 3.3 By phenomenon (exact match, selected)

| Phenomenon | rules | tfidf_crf | Sonnet |
|---|---|---|---|
| multi_event | 0.252 | 0.238 | 0.954 |
| repeated_label | 0.190 | 0.190 | 0.972 |
| mixed_realis (a report and a decoy in one message) | 0.390 | 0.203 | 0.973 |
| relayed_report | 0.374 | 0.324 | 0.994 |
| typo | 0.453 | 0.333 | 0.983 |
| acronym | 0.513 | 0.385 | 0.979 |
| malay_hokkien | 0.558 | 0.299 | 0.964 |
| chinese | 0.481 | 0.249 | 0.975 |
| no_location | 0.481 | 0.478 | 0.911 |

Luna, for comparison: multi_event 0.811, no_location 0.625, chinese 0.848, typo 0.855. Its losses against Sonnet are concentrated in multi-event and location-null cases.

Full table: `results/summary.json`. Sonnet's weakest slice is `no_location` (0.911). In these cases it sometimes returns a vague place ("hub", "lobby") where the gold location is null.

### 3.4 False-event rate on decoys (lower is better)

| Decoy type | rules | tfidf_crf | tfidf_crf_t05 | Sonnet |
|---|---|---|---|---|
| request ("pls PO at 3pm") | 0.155 | 0.628 | 0.473 | 0.000 |
| plan ("will DO tmr") | 0.112 | 0.376 | 0.424 | 0.000 |
| question ("u PO already?") | 0.069 | 0.623 | 0.623 | 0.000 |
| conditional ("if no one, return") | 0.271 | 0.659 | 0.694 | 0.000 |
| negation ("haven't PO yet") | 0.102 | 0.559 | 0.373 | 0.017 |
| failed delivery ("recipient not home") | 0.170 | 0.585 | 0.851 | 0.011 |
| habitual ("usually drop at guardhouse") | 0.103 | 0.638 | 0.759 | 0.000 |
| chit-chat | 0.021 | 0.376 | 0.258 | 0.000 |

The trained classifier's main failure is realis: telling a report that something happened apart from a request, plan or question about it. TF-IDF features see "PO", "parcel" and a time, and the classifier fires. The cue words that mark a decoy ("pls", "can", "will", "?") get too little weight when the template family is new. The rules have those cue words hard-coded, so they hold up far better on decoys but miss many real events.

### 3.5 Per-label label-only F1

| Label | rules | tfidf_crf | Sonnet |
|---|---|---|---|
| PICKED_UP | 0.824 | 0.597 | 0.999 |
| DROPPED_OFF | 0.756 | 0.587 | 0.995 |
| NOT_PICKED_UP_NO_SHOW | 0.590 | 0.672 | 0.996 |
| MISSING_NOT_FOUND | 0.896 | 0.687 | 1.000 |
| RETURNED_CANCELLED | 0.922 | 0.667 | 0.997 |

## 4. Diagnostics

### 4.1 Why the trained classifier loses to rules: template generalisation

As a diagnostic (`results/diagnostics/`), I retrained `tfidf_crf` on a random 90% of `train.jsonl` and tested it on the other 10%. Both parts come from the same template families.

| Test condition | tfidf_crf exact | strict F1 | FER | rules exact |
|---|---|---|---|---|
| Same template families (in-distribution) | 0.831 | 0.876 | 0.087 | 0.573 |
| Held-out template families (programmatic test) | 0.323 | 0.438 | 0.511 (all test) | 0.517 |

On familiar phrasings, the trained model beats the rules by a wide margin. On new phrasings it falls below them. This is the classic memorisation gap. A classical model trained on a small or narrow labelled set looks strong when tested on held-out rows of that same set, and much weaker on genuinely new phrasings. The literature review (`reports/Singlish parcel chat classifier review.md`) flags the same risk for published classical baselines.

I also checked whether the threshold tuning was to blame. Fixing every threshold at 0.5 barely changes exact match (0.395 vs 0.382). The problem is the features, not the operating point.

### 4.2 Where Sonnet fails (47 of 2,000 messages wrong)

| Error type | Count | Typical example |
|---|---|---|
| Span only (labels right, location boundary wrong) | 38 | Includes a unit number such as `#03-102` that the gold span leaves out; quotes "hub" where gold is null; adds a trailing number |
| Missed event | 4 | The last event in a long multi-event message |
| Extra event | 4 | A negation or failed delivery read as a real event |
| Invalid (unresolvable quote) | 1 | The quoted location was not found verbatim in the text |

Most of Sonnet's remaining errors depend on span conventions rather than understanding: label-only F1 is 0.997. A few examples in the prompt showing the location span rules would likely remove most of the 38 span errors. That run was not done, to keep the comparison zero-shot.

## 5. Speed and cost

### 5.1 Latency and throughput

| System | Latency for one message | Throughput | Training | Model size |
|---|---|---|---|---|
| rules | p50 0.06 ms / p95 0.15 ms | ≈13,000 msg/s (1 core) | none | ~0 |
| tfidf_crf | p50 1.56 ms / p95 2.02 ms / p99 2.42 ms | ≈5,060 msg/s (1 core); 0.19 CPU-s per 1k msgs | 8.7 s | 2.5 MB |
| Sonnet 5.5, single message | ≈2.3–2.9 s in-agent (median 2.59 s); ≈6 s including agent start-up | — | none | hosted |
| Sonnet 5.5, batches of 250 | 0.20–0.33 s per message (median 0.30 s) | ≈12–13 msg/s with 4 batches in parallel | none | hosted |

How the Sonnet timings were measured: Sonnet was run through Claude Code subagents, not direct API calls, so the timings are in-agent wall clock (`results/speed/sonnet55_zeroshot.json`, raw stamps in `results/raw/sonnet55/timing/` and `probes/`). Direct API latency for a short structured-output call is usually lower than the 6 s figure, which includes agent start-up, and higher than the 0.3 s figure, which spreads one long generation across 250 messages. Read them as order-of-magnitude figures. Either way:

- one message takes about 1,000× longer with Sonnet than with tfidf_crf, and about 40,000× longer than with the rules
- batching narrows this to about 200× and 5,000× (0.30 s vs 1.56 ms and 0.06 ms per message)

### 5.2 Cost per 1,000 messages (estimate)

Assumptions: Sonnet 5.5 costs $2 per 1M input tokens, $10 per 1M output tokens and $0.10 per 1M cached-input tokens. Each call has a ~950-token instruction prefix. Messages average 45 characters, about 25 tokens, and each output is about 35–40 tokens.

| Setup | Estimated $/1k messages |
|---|---|
| One API call per message, no caching | ≈ $2.3 |
| One call per message, instruction prefix cached | ≈ $0.5 (only if the prefix meets the model's minimum cacheable length; pad the examples or skip caching) |
| Batches of 250 per call | ≈ $0.4 |
| Observed subagent run (≈340 tokens/msg including agent overhead) | ≈ $1–3 (upper bound; agent overhead not separable) |
| rules / tfidf_crf on one CPU core | ≈ $0.00 marginal (0.19 CPU-s per 1k msgs) |

At 100,000 messages a day, Sonnet costs roughly **$40–230 a day**, depending on batching and caching. The classical systems are effectively free.

## 6. Caveats

1. **Synthetic data only.** There is no real chat data. Real driver messages will be messier: voice-to-text output, photo captions, long threads. Absolute numbers will move. The rankings and the size of the gaps are the robust result.
2. **Possible LLM self-preference.** Sonnet wrote two of the three test slices and then classified them. Mitigations:
   - A separate generator agent wrote those slices, and the classifier got blinded inputs.
   - The third slice is programmatic, and Sonnet's best score is on that slice (0.996 vs 0.948 / 0.966).
   - The other agent's comparator (GPT-6 Luna, separate model family) lands in the same place: 0.895 exact match, far above classical. Its distance from Sonnet (−0.08) is the upper bound on what self-preference could explain.
3. **The classical baselines are honest but not maximal.** Stronger classical options were not run:
   - fine-tuning a small transformer (ADR 0002, deferred)
   - training on a mix of programmatic and LLM-written messages
   - augmenting the rules for multi-event messages

   §9 measures the first of these: a distilled mt5-small closes about 45% of the gap between the rules and Sonnet (0.568 → 0.751, against 0.977).
4. **The timings are not from production.** Sonnet's speed was measured through agent harnesses (§5.1). The classical speed was measured in-process on one core, with no network or serialisation overhead.
5. **The programmatic slice comes from the same generator as training,** only with held-out template families and towns. It is a fair test of generalisation to new phrasings but easier than real traffic.

## 7. Trade-off summary

| If you need… | Pick | Why |
|---|---|---|
| Highest accuracy, few or no labels, fast iteration on the label set | LLM (Sonnet 5.5; GPT-6 Luna also strong at 0.895) | 0.977 exact match zero-shot; handles multi-event messages, decoys and code-mixing; changing a label means editing the prompt, not relabelling |
| Very high volume or very low latency, at no cost | Rules as a pre-filter or fallback | Sub-millisecond, low FER (0.11), but misses about half the no-shows and most multi-event messages |
| A trained classical model | Only with representative training data covering many phrasings | Beats the rules in-distribution (0.83) but drops to 0.32 on new phrasings and over-fires on decoys |
| Production path | Sonnet labels the data, then a small distilled model serves traffic, with the LLM kept for low-confidence messages | Measured in §9: `distil_mt5` alone gets 0.751 at ~76 ms on CPU; routing 17% of messages to Sonnet gives 0.847 and 30% gives 0.895, at a fraction of the all-LLM cost |

## 8. Reproduce

```bash
pip install -r requirements.txt
python3 datagen/generate.py                      # programmatic splits (seed 2026)
./run_classical.sh                               # rules, tfidf_crf, ablation, speed
python3 -m src.llm.resolve --gold data/test_*.jsonl --raw results/raw/sonnet55/outputs/*.jsonl --out results/predictions/sonnet55_zeroshot.jsonl
python3 -m src.eval.score --gold data/test_*.jsonl --pred results/predictions/<system>.jsonl --out results/metrics/<system>.json
python3 -m src.eval.compare sonnet55_zeroshot rules
python3 -m src.eval.summarize rules tfidf_crf tfidf_crf_t05 sonnet55_zeroshot
# distillation (§9): transfer set, teacher resolution, students, speed, cascades
python3 -m src.distill.build_transfer            # needs data/distill/raw/xfer_*.draft.jsonl
python3 -m src.distill.teacher                   # needs results/raw/distill_teacher/outputs/*.jsonl
./run_distill.sh                                 # SKIP_TRAIN=1 reuses models/ ; trains ~50 min on 4 cores otherwise
```

## 9. Distilled small model (ADR 0008)

**Question.** Can Sonnet's accuracy be moved into a small CPU model, by labelling unlabelled text with Sonnet and training on it? And how much LLM traffic does a confidence-based fallback need?

### 9.1 Setup

| Item | Value |
|---|---|
| Transfer set (stand-in for unlabelled traffic) | 3,899 Sonnet-written messages: 3,509 train / 390 dev. Written by 8 generator agents with different style briefs: terse acronyms, chatty Singlish, Malay-heavy, Chinese/Hokkien, multi-stop routes, decoy-heavy, dispatcher/relayed, typos and voice-to-text. After filters: 28 near-duplicates of test messages (character 5-gram Jaccard ≥ 0.8), 10 test-town mentions and 22 exact duplicates were dropped. Codex's independent split audit found 0 transfer/test overlaps. |
| Teacher | Sonnet 5.5 zero-shot, the same canonical prompt and resolver as §2, blinded batches of 250. 0 of 3,899 outputs were invalid. Agent time was about 0.32 s per message. |
| Teacher noise | Teacher vs the generators' own intended labels: exact 0.901, strict F1 0.906, label F1 0.968. Part of the disagreement is generator error (for example "please DO blk 224 first" tagged as a drop-off). |
| Students | `mt5_*`: google/mt5-small seq2seq, pruned to a 24–27k vocabulary (69–71M parameters). Target is `LABEL @ quote ; …` or `NONE`; quotes are resolved like the LLM's. Pieces outside the vocabulary are spelled out as characters (ADR 0008). `distil_tfidf*`: the §2 TF-IDF+LR+CRF pipeline, retrained. |
| Conditions | **A** template gold only (7,500) · **B** gold + teacher-labelled transfer (11,009) · **C** gold + transfer with generator labels (TF-IDF only) |
| Training | AdamW 5e-4, batch 16, 4 epochs, best dev epoch kept, CPU only (4 cores) |

### 9.2 Accuracy (2,000 test messages)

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

### 9.3 Cascade: student first, Sonnet for low-confidence messages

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

### 9.4 Speed and cost (4-core CPU)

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

### 9.5 Caveats specific to distillation

1. **How the transfer text was made.** It is LLM-written, and several generator agents built it from clause banks they wrote themselves (Python scripts that combine 100–200 hand-written templates), rather than writing each line freehand. Real unlabelled traffic would be more varied, and probably easier to learn from per message.
2. **Same family.** Sonnet wrote the transfer text and labelled it, and it also wrote two test slices. The programmatic slice (+0.09) is the clean read of the gain.
3. **One seed, untuned.** Each student was trained once, with one seed and fixed hyperparameters. Run-to-run variance is not measured, and more epochs, a larger transfer set or a bigger student would probably help.
4. **Cascade measured offline.** The cascade reuses Sonnet's batched test predictions. A live cascade adds a second network call to the routed messages' latency.
5. **mt5 speed is CPU, unoptimised.** It is fp32 PyTorch with greedy decoding. ONNX or int8 quantisation would probably cut latency by 2–4× (not measured).

### 9.6 Takeaway

- **Distillation works here.** Labelling about 3,900 unlabelled messages with Sonnet lifts a CPU seq2seq model from 0.645 to 0.751 exact match, and a classical model from 0.382 to 0.593.
- **Teacher labels beat generator labels.** On the same text, the teacher's labels trained better than the generators' own intended labels (+0.041).
- **The fallback is where the payoff is.** The student serves most traffic, and Sonnet takes the least-confident 17–30%. That reaches 0.85–0.90 exact match while sending 70–83% of messages to no LLM at all.
- **If accuracy above about 0.95 is required,** Sonnet-only is still the answer on this data.
