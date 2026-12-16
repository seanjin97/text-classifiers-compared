# text-classifiers-compared

Research comparing traditional text-analysis tools, fine-tuned small transformers, generative LLMs and decision/classifier models (TypeSafe JEV, Microsoft-Decision-1) on **accuracy, speed and cost**. The task is turning unstructured chat text into structured JSON with custom labels.

**Use case:** Singlish parcel/courier driver chat (PO / DO / DP typos, Malay/Hokkien loanwords, some Chinese characters). The event types are `PICKED_UP`, `DROPPED_OFF`, `NOT_PICKED_UP_NO_SHOW`, `MISSING_NOT_FOUND`, `RETURNED_CANCELLED` and none. A message can hold several events, each with a location. Only reports of events that actually happened count; requests or plans do not.

## Start here

- [Acronym map](docs/acronym-map.md) — pp, F1, FER, p95, model names and courier shorthand.

**First milestone** — Label each message with one Sonnet 5.5 call, without additional training. Evaluate Luna on the same inputs. The [roadmap](docs/implementation.md) leads from validated events to a future timeline for each chat.

- [Run the Sonnet JSON worker](docs/sonnet-worker.md) locally or on Cloud Run.
- [Replay the benchmark](docs/replay.md) using frozen predictions or retrain local classifiers.
- [Implementation roadmap](docs/implementation.md) · [Architecture decisions](docs/adr/) · [Inference settings](docs/inference-config.md)

## Reports

| Question | Evidence |
|---|---|
| Which methods suit courier chat? | [Literature review](reports/Singlish%20parcel%20chat%20classifier%20review.md) and [research notes](research_notes/) |
| How accurately do models extract events and locations? | [Shared benchmark](reports/benchmark-results.md) and [machine-readable summary](results/summary.json) |
| How much does a small student gain from teacher labels and fallback? | [Distillation and routing](reports/distillation-results.md) and [split audit](reports/split-audit.md) |
| Can a small local Qwen model classify event types? | [Label-set comparison](reports/qwen-results.md) |
| How was the Codex model chosen? | [Pilot](reports/codex-pilot.md) |

## Repository layout

- [src/](src/) contains classical models, LLM runners, distilled students, shared evaluation and timing tools.
- [data/](data/) contains the benchmark splits. [datagen/](datagen/) builds synthetic inputs.
- [results/](results/) holds raw outputs, predictions, metrics and timing measurements.
- [tests/](tests/) contains regression tests and fixtures. [state.md](state.md) tracks agent handoffs.

> **Caveat:** the research was done while arxiv.org, aclanthology.org and several vendor sites were blocked. Many figures come from search excerpts and are marked `(search extract)` / `[unverified]` in the review.

## Status

1. Literature review (done)
2. Custom synthetic benchmark specified (ADRs 0004–0007) and generated: 10,000 messages (done)
3. [Sonnet 5.5 vs GPT-6 Luna by generator](reports/benchmark-results.md#sonnet-vs-luna-by-generator) — 97.65% vs 89.55% exact match on 2,000 synthetic messages. Both scored higher than rules (56.75%).
4. Distilled small model and Sonnet fallback (done; [distillation report](reports/distillation-results.md)): `distil_mt5` 0.751 on CPU, 0.847 with 17% sent to Sonnet
5. Next — Validate direct inference on real chats and measure API cost and latency.
6. Future — Build per-chat timelines with links to the source messages.
