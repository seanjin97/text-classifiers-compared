# Benchmark results: CPU classifiers, Sonnet 5.5 and GPT-6 Luna on Singlish parcel event reports

[Acronym map](../docs/acronym-map.md) · Metrics, models and courier shorthand

Status: first full run plus the [distillation experiment](distillation-results.md), 2026-12-16. All numbers below can be reproduced from files in this repository (`results/`). Decisions behind the setup are in `docs/adr/0004`–`0008`.

## 1. Question and short answer

**Question.** For driver chat messages written in Singlish (acronyms, typos, Malay/Hokkien words, Chinese characters), how do cheap classical systems compare with a modern LLM? The task is to turn each message into `{"events":[{"label","location"}]}`, counting actual event reports only and ignoring requests, plans, questions and similar decoys.

**Short answer.**

- **Full extraction** — Sonnet 5.5 matched 1,953/2,000 messages (97.65%), GPT-6 Luna matched 1,791 (89.55%) and rules matched 1,135 (56.75%). Exact match requires every event label and location, including repeats.
- **[Generator bias check](#sonnet-vs-luna-by-generator)** — Luna had no role in generating the test set. Sonnet led on both halves, with a smaller lead on Sonnet-written messages (+6.30 points) than on seeded templates (+9.90). Independent human-labelled chats are still needed.
- **Speed and cost:** the classical systems are about **1,000–10,000× faster per message** and cost nearly nothing to run.
- **The main finding about the trained classifier:** TF-IDF + logistic regression + CRF scores 0.83 when it is tested on phrasings it saw in training. On new phrasings it drops to 0.32. Its biggest weakness is that it tags requests and plans as events: on decoy messages it outputs a false event about half the time (false-event rate 0.51). Sonnet's false-event rate is 0.003.
- **[Distillation](distillation-results.md)** a CPU mt5-small model trained on Sonnet-labelled messages reaches **0.751** exact match at about 76 ms per message, with no API cost. That is +0.106 over the same model without Sonnet labels and +0.18 over the rules. Sending its least-confident 17% of messages to Sonnet gives **0.847**, and sending 30% gives 0.895, which is GPT-6 Luna's level.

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
| [nearest](../src/classical/nearest.py) | Character TF-IDF 1-NN with literal context for span transfer | 7,500 training messages |
| `rules` | Clause splitter, lexicons for acronyms (PO/DO/DP…), realis cue words (pls, can, will, if, tmr…), regex location grabber | none |
| `tfidf_crf` | Clause-level TF-IDF (word 1–2 + char_wb 3–5), one-vs-rest logistic regression with per-label thresholds tuned on dev, plus a BIO CRF location tagger (sklearn-crfsuite) | 8.7 s on 12,031 clauses |
| `tfidf_crf_t05` | Same, but every threshold fixed at 0.5 (sensitivity ablation) | same |
| `sonnet55_zeroshot` | Sonnet 5.5, zero-shot prompt (`src/llm/prompt.md`), blinded inputs (id + text), batches of 250. The model quotes each location verbatim and the quote is resolved to offsets (`src/llm/resolve.py`) | none |
| `gpt6_luna_codex` | GPT-6 Luna, low effort, blinded ID and text batches of 50, 100 or 250. Same guide and quote resolver as Sonnet. | none |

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
| nearest | 0.231 [0.188, 0.277] | 0.111 | 0.111 | 0.456 | 0.005 | 0.554 | 0.555 | 0 |
| rules | 0.568 [0.500, 0.637] | 0.488 | 0.610 | 0.817 | 0.510 | 0.107 | 0.454 | 0 |
| tfidf_crf | 0.382 [0.335, 0.434] | 0.451 | 0.484 | 0.633 | 0.614 | 0.511 | 0.912 | 0 |
| tfidf_crf_t05 | 0.395 [0.339, 0.454] | 0.456 | 0.488 | 0.632 | 0.604 | 0.480 | 0.969 | 0 |
| **sonnet55_zeroshot** | **0.977 [0.968, 0.983]** | **0.973** | **0.984** | **0.997** | **0.976** | **0.003** | **0.996** | 0.001 |
| gpt6_luna_codex † | 0.895 [0.871, 0.917] | 0.890 | 0.915 | 0.973 | 0.912 | 0.021 | 0.872 | 0 |

† GPT-6 Luna used low effort and blinded inputs. The [Codex runner](../src/llm/codex.py) validates IDs and calls the shared quote resolver. See [inference settings](../docs/inference-config.md) and [replay steps](../docs/replay.md).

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
| nearest | 0.199 | 0.322 | 0.202 |
| rules | 0.517 | 0.570 | 0.666 |
| tfidf_crf | 0.323 | 0.448 | 0.432 |
| sonnet55_zeroshot | 0.996 | 0.948 | 0.966 |
| gpt6_luna_codex | 0.897 | 0.862 | 0.926 |

#### Sonnet vs Luna by generator

Matched [Sonnet predictions](../results/predictions/sonnet55_zeroshot.jsonl) and [Luna predictions](../results/predictions/gpt6_luna_codex.jsonl) by message ID against the same frozen gold labels. Each “only” column counts messages where exactly one model got the complete event set right.

| Source | Messages | Sonnet 5.5 | GPT-6 Luna | Sonnet lead (percentage points, pp) | Sonnet only | Luna only |
|---|---:|---:|---:|---:|---:|---:|
| Seeded templates | 1,000 | 99.60% | 89.70% | +9.90 | 102 | 3 |
| Sonnet-written natural chat | 500 | 94.80% | 86.20% | +8.60 | 49 | 6 |
| Sonnet-written hard contrasts | 500 | 96.60% | 92.60% | +4.00 | 20 | 0 |
| **Sonnet-written subtotal** | **1,000** | **95.70%** | **89.40%** | **+6.30** | **69** | **6** |
| **All messages** | **2,000** | **97.65%** | **89.55%** | **+8.10** | **171** | **9** |

The [overall paired 95% interval](../results/metrics/compare_sonnet55_zeroshot_vs_gpt6_luna_codex.json) is +5.91 to +10.26 percentage points. It describes the performance gap on this benchmark. It cannot quantify generator bias.

Sonnet’s lead was 3.60 points smaller on the messages its family wrote. The two halves differ in difficulty, language and label mix. Both are synthetic, and [Sonnet agents also helped build the template generator](../docs/adr/0004-synthetic-benchmark-data.md). Neither half provides an independent human reference.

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

### Paired results and contrast groups

- Of Luna’s 209 errors, 124 had correct label counts and incorrect spans or pairings. Across 1,233 event-bearing messages, exact match was 84.35% for Luna, 36.50% for rules, 31.47% for LR/CRF and 9.65% for nearest neighbour.
- Luna corrected 722 rules misses. Rules corrected 66 Luna misses. The exact-match gain was **32.8 points** (paired 95% interval 26.2–39.5, 1,000 resamples with the shared scorer).
- Among 767 negatives, Luna invented 16 events at message level, rules 82. LR/CRF recovered more no-shows but triggered on 392 negatives. Check threshold transfer on new templates before using it.
- Luna got every member right in 135/166 contrast groups, rules in 51/166. Resampling whole groups gives a 95% interval of +21.4 to +30.6 points for Luna's message-level gain on this slice.
- The shared scorer groups programmatic templates but resamples Sonnet-written messages individually. It can understate uncertainty when related messages move together.
- [Sonnet 5.5](../results/metrics/sonnet55_zeroshot.json) matched 1,953/2,000 messages (97.65%). It won 171 cases and Luna won 9. The paired advantage was 8.10 points (95% interval 5.91–10.26).
- On 302 multi-event messages, Sonnet got 288 right and Luna got 245. Test repeated events and location attachment first.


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

- Original 1-NN fit took 0.56 s. Warm batch-one p50/p95/p99 were 0.71/1.07/1.50 ms. Batch 64 reached 2,488 messages/s. CPU time was 0.75 s per 1,000. Serialized size was 13.9 MB. See the [replay timing](../results/speed/nearest.json) for the consolidation run.
- Five independent Luna probes took 5.19, 4.34, 5.82, 4.69 and 6.17 s from reading instructions through first write. One initial probe failed to write and was repeated. Four timed 100-message programmatic jobs took 54.7–59.5 s each.
- Agent times include tools and exclude launch. Mixed batch sizes, retries and incomplete timestamps prevent a reliable total throughput estimate. Direct API latency and dollar costs remain unknown.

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

1. **Synthetic data only.** Accuracy and model rankings may change on real driver conversations.
2. **Possible generator bias.** Separate agents generated and classified the messages. Both classifiers received blinded inputs. The shared scorer compared predictions with frozen labels. Shared writing and labelling conventions could still favour Sonnet. Prompts, reasoning settings and batch sizes also differed.
   - Validate both models on the same anonymised driver chats. Have independent human reviewers label and adjudicate them before seeing either model’s output. Freeze prompts and report paired differences grouped by chat.
3. **The classical baselines are honest but not maximal.** Stronger classical options were not run:
   - fine-tuning a small transformer (ADR 0002, deferred)
   - training on a mix of programmatic and LLM-written messages
   - augmenting the rules for multi-event messages

   The [distillation report](distillation-results.md) measures the first of these: a distilled mt5-small closes about 45% of the gap between the rules and Sonnet (0.568 → 0.751, against 0.977).
4. **The timings are not from production.** Sonnet's speed was measured through agent harnesses (§5.1). The classical speed was measured in-process on one core, with no network or serialisation overhead.
5. **The programmatic slice comes from the same generator as training,** only with held-out template families and towns. It is a fair test of generalisation to new phrasings but easier than real traffic.

## 7. Trade-off summary

| If you need… | Pick | Why |
|---|---|---|
| Highest accuracy, few or no labels, fast iteration on the label set | LLM (Sonnet 5.5; GPT-6 Luna also strong at 0.895) | 0.977 exact match zero-shot; handles multi-event messages, decoys and code-mixing; changing a label means editing the prompt, not relabelling |
| Very high volume or very low latency, at no cost | Rules as a pre-filter or fallback | Sub-millisecond, low FER (0.11), but misses about half the no-shows and most multi-event messages |
| A trained classical model | Only with representative training data covering many phrasings | Beats the rules in-distribution (0.83) but drops to 0.32 on new phrasings and over-fires on decoys |
| Production path | Sonnet labels the data, then a small distilled model serves traffic, with the LLM kept for low-confidence messages | Measured in the [distillation report](distillation-results.md): `distil_mt5` alone gets 0.751 at ~76 ms on CPU; routing 17% of messages to Sonnet gives 0.847 and 30% gives 0.895, at a fraction of the all-LLM cost |

## 8. Reproduce

See [the replay guide](../docs/replay.md) for frozen model outputs, local retraining, contrast groups and the summary. [Distillation](distillation-results.md#reproduce) has its own training steps.
