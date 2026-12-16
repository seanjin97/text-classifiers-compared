# Custom text classifiers · what to build first

**Start with one structured extractor and a small human-scored test set.** With labelled data, add a CPU baseline immediately. Spend the first iteration finding where the system confuses requests with reports or swaps locations.

The [literature review](../reports/Singlish%20parcel%20chat%20classifier%20review.md) supports testing these options. In the [2,000-message synthetic comparison](../comparators/results.md), GPT-6 Luna reached 89.55% exact match and the separate Sonnet run reached 97.65%. Rules led the CPU models (56.75%). Prioritise location extraction and validate on independent driver messages. Some published figures still need verification.

## Day one

- **CPU reference** — Start with rules for known acronyms and request cues. On [label sets alone](../comparators/qwen/README.md), rules reached 78.85% exact match and frozen Qwen2.5-0.5B with a logistic layer reached 46.10%. Keep span extraction in the separate end-to-end score.

- **Python + uv** — Pin dependencies. Use JSONL for examples and predictions. Record message ID, split, source family and schema version.
- **Pydantic + pytest** — Validate the [event contract and examples](adr/0001-output-contract.md). Preserve original text for spans. Test cleaning on a separate copy using the [preprocessing and tokenisation plan](preprocessing.md).
- **One fast instruction model** — Use an approved structured-output API or a local model for sensitive chat. Pin the model and prompt. Ask for verbatim location quotes, resolve unique matches to offsets and flag ambiguous matches for review.
- **scikit-learn** — Score predictions. Once each label has positives and negatives, combine word 1–2 grams and character 3–5 grams with TF-IDF and one-vs-rest logistic regression.
- **First deliverable** — Hand-label 30 development messages covering all labels, none and multi-event cases. Run a batch and inspect every mismatch. Save a repeatable test for each new failure. Keep this set separate from final scoring.

## Roadmap

| Stage | Working system | Move forward when |
|---|---|---|
| 1 · No training labels | Prompted extraction → validation → human confirmation. Compare with acronym and request rules. | Reviewers agree on edge cases and the [independent test set](adr/0003-evaluation.md) is reserved. |
| 2 · First labels | Train the CPU baseline. Link known places within each clause. Flag ambiguous pairs. Try SetFit if labels are scarce. | Error counts show which failures dominate. Fix annotation disagreements before adding models. |
| 3 · Stable taxonomy | Compare XLM-R base via Hugging Face Transformers with the CPU baseline at 8, 32, 128 and 256 positives per label where available. Test GLiNER for missing spans. | A candidate improves the target metric at acceptable cost. If spans are correct but paired wrongly, test an event-to-span linker. |
| 4 · Shadow traffic | Replay the same messages through local-only, LLM-only and [routed](adr/0002-model-routing.md) systems. Keep operational writes disabled. | Choose the lowest-cost system that clears the release checks below. Keep a single model if routing adds no value. |

## Distillation checkpoint

- [ADR 0008](adr/0008-distilled-student.md) tests whether varied Sonnet-labelled examples improve the student. Compare gold-only and augmented students on shared gold. Report teacher agreement separately.
- [Split audit](../comparators/distill/README.md) — Keep all 2,000 test rows for comparability and check the 1,992 without flagged training matches. Set the 20% routing target on transfer dev only. Freeze the cutoff and report actual held-out escalation.
- Compare student-only, routed and teacher-only exact match, strict F1, false events and paired intervals by source. Include student cost on every message plus fallback cost on escalations. Measure end-to-end tail latency before promotion.

## Target architecture to test

- Original message → lexical cues + local classifier → extract and link locations per event.
- Confident, consistent output → validate → emit events or an empty list.
- Uncertain label, rule conflict or ambiguous link → full LLM extraction → validate → human review if unresolved.
- Audit a random sample of accepted and empty outputs alongside escalations. Feed adjudicated errors into the next training split.
- Roll out gradually. Keep the previous model, prompt and thresholds together for rollback.

## Scorecard and release checks

| Question | Track |
|---|---|
| Is the whole message right? | **Primary** · Exact match of unordered event records including spans, nulls and duplicate counts. Report overall and event-bearing messages separately. Count unresolved cases as misses. |
| What broke? | Per-label precision, recall and support, macro/micro F1, exact span F1 and paired event–span F1. Break down by dialect, typo, rare label and multi-event slices. |
| Did we invent an event? | Fraction of request or plan messages that generated any event. Track no-show recall separately. |
| Does routing help? | Automatic coverage, error rate among auto-accepted messages, escalation and review rates, invalid output and timeout rates. |
| What does it cost? | End-to-end p50/p95 latency, messages/s and cost per 1,000 including fallback, retries and review. Use identical inputs, hardware and concurrency. Measure APIs from Singapore. |

- **Before testing** — Agree minimum critical-label recall, maximum false-event rate, p95 budget and review capacity with operations. These limits remain open. Tune only on development data.
- **Before promotion** — Compare paired results with 95% bootstrap intervals by conversation or template. Require all limits to hold on representative traffic. If results are inconclusive, keep the incumbent and collect more examples.
- **After release** — Review audited errors and label mix weekly. Revert to the prior version or human confirmation if a limit is breached.
