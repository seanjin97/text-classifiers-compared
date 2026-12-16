# Roadmap · from chat messages to event timelines

[Acronym map](acronym-map.md) · Metrics, models and courier shorthand

**Start with one frontier LLM call per message.** Use the existing Sonnet 5.5 worker to label events without task-specific training. Evaluate GPT-6 Luna as an alternative on the same messages. The eventual product is a timeline for each chat.

## Why start here

On [2,000 held-out synthetic messages](../results/summary.json), exact match required every event label, location span and repeated occurrence to be correct.

| System | Exact match | False-event rate on negatives |
|---|---:|---:|
| Sonnet 5.5 | 97.65% | 0.26% |
| GPT-6 Luna | 89.55% | 2.09% |
| Distilled mT5 | 75.15% | 13.30% |

These [agent-based runs](inference-config.md) justify a pilot. Production API quality, latency and cost still need measurement. The benchmark scored messages independently and did not test chronology.

## 1 · Label individual messages now

- **Stack** — Python, FastAPI, Pydantic, Anthropic structured outputs and Docker. [Run the worker](sonnet-worker.md) locally or on private Cloud Run.
- **Flow** — Original message → one model call → validate labels and verbatim location quotes → return JSON. [The worker](../demo.py) currently supports Sonnet. Luna requires a separate integration.
- **Contract** — Follow the [five event definitions](labeling-guidelines.md). Preserve order of mention and repeated events. Use `null` for an unstated location and `{"events":[]}` for no reportable event. Keep failed calls and invalid results distinct from empty results.

For `PO liao at Jurong East, DO done at Bedok, later collect AMK`, the expected response is

```json
{"events":[{"label":"PICKED_UP","location":"Jurong East"},{"label":"DROPPED_OFF","location":"Bedok"}]}
```

The planned AMK pickup creates no event.

## 2 · Validate on real chats before rollout

- Collect approved, anonymised messages. Have people independently label a representative sample and resolve disagreements. Split by chat so related messages stay together. Use labels for evaluation and prompt checks.
- Replay the same inputs through each available endpoint. Record the model version, prompt, schema, inference settings, token usage and charges. Resolve quotes to [original offsets](adr/0001-output-contract.md) for scoring. Flag ambiguous matches.
- Measure whole-message exact match overall and on event-bearing messages, strict event F1, false events on requests and plans, no-show recall, invalid outputs, p50/p95 latency and cost per 1,000 messages including retries and review.
- Agree quality, latency and spend limits before scoring. Run in shadow mode with human review. Choose one model that clears the limits. If neither qualifies, inspect errors and retest on fresh chats before automating decisions.

## 3 · Retain evidence for each chat

Proposed integration work after the pilot. Keep the worker stateless.

- The caller stores `chat_id`, `message_id`, the source timestamp with time zone, extraction status and model/prompt/schema versions alongside the result. Keep a permission-controlled reference to the source message.
- Index each event within its message. Reprocessing the same message version must not duplicate events. Preserve corrections and distinguish them from genuinely repeated pickups or deliveries.
- Audit sampled outputs, including empty responses. Keep the previous configuration available for rollback.

## 4 · Future work — construct one timeline per chat

- Start with message order within each chat. Distinguish when an event was reported from when it occurred. Leave unknown occurrence times unset.
- Link every entry to its source. Handle delayed reports, corrections, retractions and repeated mentions across messages. Keep different parcels distinct when the evidence supports it.
- Test on complete, human-annotated conversations. Measure missing and duplicate events, ordering accuracy, correction handling and source traceability. Message-level accuracy alone cannot establish timeline quality.

## When to revisit training

Keep [distillation and fallback](../reports/distillation-results.md) optional. Reopen [ADR 0002](adr/0002-model-routing.md) if measured cost, latency, privacy or quality constraints justify a second model. Compare any candidate with direct inference on the same chats, including review and fallback costs.
