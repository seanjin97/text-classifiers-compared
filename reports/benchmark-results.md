# Benchmark results: classical classifiers vs Sonnet 5.5 on Singlish parcel event reports

Status: first full run, 2026-12-16. All numbers below can be reproduced from files in this repository (`results/`). Decisions behind the setup are in `docs/adr/0004`–`0007`.

## 1. Question and short answer

**Question.** For driver chat messages written in Singlish (acronyms, typos, Malay/Hokkien words, Chinese characters), how do cheap classical systems compare with a modern LLM? The task is to turn each message into `{"events":[{"label","location"}]}`, counting actual event reports only and ignoring requests, plans, questions and similar decoys.

**Short answer.**

- **Accuracy:** Sonnet 5.5 zero-shot, with no training data, gets **0.977 exact match** across 2,000 held-out test messages. The best classical system gets **0.568**, and that is the hand-written rules, not the trained classifier.
- **Speed and cost:** the classical systems are about **1,000–10,000× faster per message** and cost nearly nothing to run.
- **The main finding about the trained classifier:** TF-IDF + logistic regression + CRF scores 0.83 when it is tested on phrasings it saw in training. On new phrasings it drops to 0.32. Its biggest weakness is that it tags requests and plans as events: on decoy messages it outputs a false event about half the time (false-event rate 0.51). Sonnet's false-event rate is 0.003.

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

### 2.1 LLM inference configurations (as run)

Neither LLM was called through its provider API. Each ran as a coding-agent subagent, so the harness, not this project, controlled most sampling settings. Cells marked *not recorded* are settings that were not set explicitly and not logged. Treat them as unknown, not as API defaults.

| Setting | Sonnet 5.5 (`sonnet55_zeroshot`, Claude Code) | GPT-6 Luna (`gpt6_luna_codex`, Codex) |
|---|---|---|
| Model | `claude-sonnet-5-5`, via Claude Code subagents with `model: sonnet`. The ID was confirmed from API error messages in the same session. | `gpt-6-luna` (Codex agents) |
| Thinking / reasoning mode | Not set; Claude Code harness default, not recorded. Sonnet 5.5's API default is adaptive thinking, but the harness may override it. | Not recorded beyond "low effort" |
| Effort level | Not set (the Agent tool's `effort` was omitted, so the agent ran at its usual effort); value not recorded | **low** (explicit) |
| Temperature / top-p | Not settable: Sonnet 5.5 rejects non-default sampling values | Not recorded |
| Max output tokens | Harness default, not recorded | Not recorded |
| Prompt | `src/llm/prompt.md` plus the labelling guide, zero-shot, no examples beyond the guide's own rows | Pilot prompt in `comparators/pilot/README.md` plus the same guide, zero-shot |
| Inputs | Blinded id + text | Blinded id + text |
| Messages per agent | 250 (8 fresh agents, 2 waves of 4) | Mostly 250; failed agents were retried at 50 or 100. Waves of up to 6. |
| Context | Fresh subagent with no inherited conversation | Fresh agent with no inherited conversation |
| Tools available | Full Claude Code tool set. Instructed not to classify with code; some agents used Python only to serialise or check quotes. | Codex tool set, same instruction |
| Output | One JSONL line per message with verbatim location quotes, resolved by `src/llm/resolve.py` | Same format, resolved by `comparators/codex.py` |
| Fallbacks / retries | No automatic model fallback configured | Failed batches re-run on smaller sizes; instructions "varied slightly in formatting and timing requests" (Codex notes) |
| Single-message probes | 5 fresh agents, one message each | 5 fresh agents |

**Implications**
- The Sonnet−Luna gap (+0.081) compares two agent setups, not two models under matched settings. Effort, thinking, batch size and harness all differ.
- Neither row is a production configuration. For a controlled comparison, rerun both through their APIs with explicit thinking, effort and `max_tokens`, one message or a fixed batch per call, and log the request bodies. For Sonnet 5.5 that means `thinking`, `output_config.effort` and structured outputs.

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

   A distilled small model would likely close part of the gap. Measuring how much is the natural next experiment.
4. **The timings are not from production.** Sonnet's speed was measured through agent harnesses (§5.1). The classical speed was measured in-process on one core, with no network or serialisation overhead.
5. **The programmatic slice comes from the same generator as training,** only with held-out template families and towns. It is a fair test of generalisation to new phrasings but easier than real traffic.

## 7. Trade-off summary

| If you need… | Pick | Why |
|---|---|---|
| Highest accuracy, few or no labels, fast iteration on the label set | LLM (Sonnet 5.5; GPT-6 Luna also strong at 0.895) | 0.977 exact match zero-shot; handles multi-event messages, decoys and code-mixing; changing a label means editing the prompt, not relabelling |
| Very high volume or very low latency, at no cost | Rules as a pre-filter or fallback | Sub-millisecond, low FER (0.11), but misses about half the no-shows and most multi-event messages |
| A trained classical model | Only with representative training data covering many phrasings | Beats the rules in-distribution (0.83) but drops to 0.32 on new phrasings and over-fires on decoys |
| Production path | Sonnet labels the data, then a small distilled model serves traffic, with the LLM kept for low-confidence messages | Keeps classical-level cost and latency for most traffic and LLM-level accuracy where it matters; this is the next experiment to run |

## 8. Reproduce

```bash
pip install -r requirements.txt
python3 datagen/generate.py                      # programmatic splits (seed 2026)
./run_classical.sh                               # rules, tfidf_crf, ablation, speed
python3 -m src.llm.resolve --gold data/test_*.jsonl --raw results/raw/sonnet55/outputs/*.jsonl --out results/predictions/sonnet55_zeroshot.jsonl
python3 -m src.eval.score --gold data/test_*.jsonl --pred results/predictions/<system>.jsonl --out results/metrics/<system>.json
python3 -m src.eval.compare sonnet55_zeroshot rules
python3 -m src.eval.summarize rules tfidf_crf tfidf_crf_t05 sonnet55_zeroshot
```
