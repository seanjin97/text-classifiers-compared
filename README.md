# text-classifiers-compared

Research comparing traditional text-analysis tools, fine-tuned small transformers, generative LLMs and decision/classifier models (TypeSafe JEV, Microsoft-Decision-1) on **accuracy, speed and cost**. The task is turning unstructured chat text into structured JSON with custom labels.

**Use case:** Singlish parcel/courier driver chat (PO / DO / DP typos, Malay/Hokkien loanwords, some Chinese characters). The event types are `PICKED_UP`, `DROPPED_OFF`, `NOT_PICKED_UP_NO_SHOW`, `MISSING_NOT_FOUND`, `RETURNED_CANCELLED` and none. A message can hold several events, each with a location. Only reports of events that actually happened count; requests or plans do not.

## Contents

- [Run the Sonnet 5.5 JSON worker](docs/sonnet-worker.md) — local Docker and private Google Cloud Run deployment.

- [Codex benchmark and replay](comparators/results.md) — GPT-6 Luna, three CPU classifiers and a paired comparison with Sonnet on all 2,000 messages.
- [Implementation roadmap](docs/implementation.md) — day-one stack, rollout stages, metrics and [proposed decisions](docs/adr/).
- [`reports/Singlish parcel chat classifier review.md`](reports/Singlish%20parcel%20chat%20classifier%20review.md): the literature review. It covers how existing studies were conducted, how close they are to this use case, how they measured accuracy and speed, and whether a custom benchmark is needed.
- [`reports/benchmark-results.md`](reports/benchmark-results.md): benchmark results. On 2,000 held-out synthetic messages, Sonnet 5.5 zero-shot gets 0.977 exact match, hand-written rules 0.568 and TF-IDF+LR/CRF 0.382. The classical systems are 1,000× or more faster and cost about nothing to run.
- Code: `datagen/` (synthetic data), `src/classical/`, `src/llm/`, `src/eval/`, `src/bench/`; data in `data/`, outputs in `results/`. Coordination with the parallel agent: [`state.md`](state.md).
- [`research_notes/`](research_notes/): the topic notes behind the review: traditional NLP, small encoders, generative LLMs, JEV / Microsoft-Decision-1, datasets, and synthetic-evaluation methodology.

> **Caveat:** the research was done while arxiv.org, aclanthology.org and several vendor sites were blocked. Many figures come from search excerpts and are marked `(search extract)` / `[unverified]` in the review.

## Status

1. Literature review (done)
2. Custom synthetic benchmark specified (ADRs 0004–0007) and generated: 10,000 messages (done)
3. Classical baselines and Sonnet 5.5 run and analysed (done; see `reports/benchmark-results.md`)
4. Distilled small model and Sonnet fallback (done; `reports/benchmark-results.md` §9): `distil_mt5` 0.751 on CPU, 0.847 with 17% sent to Sonnet
5. Next: validation on real data, and direct-API LLM runs with logged inference settings
