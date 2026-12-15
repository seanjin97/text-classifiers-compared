# Codex pilot · 42 fixture messages

Run `python comparators/replay.py` at the repository root. It refits the local model and scores both frozen agent outputs with the shared quote resolver. No LLM calls.

| Method | Exact records per message | Label errors | Location-only errors | Agent elapsed |
|---|---:|---:|---:|---:|
| Character TF-IDF 1-NN | 26/42 | 13 | 3 | — |
| GPT-6 Luna · low effort | 39/42 | 1 | 2 | 14.276 s |
| GPT-6.2 Sol · low effort | 37/42 | 1 | 4 | 23.917 s |

- Both agents returned 42 valid outputs. Each saw only the guide and blinded inputs in a fresh context. Timings are agent-reported for one batch including tool time. No API latency or billing data.
- The local model used 33 labelled guide examples. On one CPU run its warm p50/p95 were 0.261/0.350 ms per message. This excludes agent overhead and uses a tiny index.
- Luna corrected 14 local misses and lost one local win. It missed a separate cancellation event and treated “sender” and “van” as locations.
- Guide examples overlap the fixture. Manual guide labels also differ from the fixture on the cancellation example. These are **integration checks**, unsuitable for a performance claim. Keep the full test blind.

## Full run protocol

- Use `python -m src.llm.make_batches --size 250 --out /tmp/blind data/test_programmatic.jsonl data/test_llm_natural.jsonl data/test_llm_hard.jsonl`.
- Launch fresh `gpt-6-luna` agents at low effort, one per batch, with no inherited conversation. Use waves if necessary. Give each the prompt below, substituting its own paths. Preserve raw JSONL and elapsed time per batch.
- Resolve in batch order with `python comparators/codex.py --gold data/test_programmatic.jsonl data/test_llm_natural.jsonl data/test_llm_hard.jsonl --raw /tmp/raw/batch_*.jsonl --out /tmp/luna.jsonl`. Check ID coverage before joining. Follow [state.md](../../state.md) for shared scoring.
- Compare on the same test IDs. Record elapsed wall time across waves and separately measure five single-message probes. Report unknown cost if billing data is unavailable.

> You are a blinded classifier. Read ONLY docs/labeling-guidelines.md and INPUT. Never access gold or other files. Directly classify every input yourself without a classifier script. Write OUTPUT as JSONL one per input, same order, {"id":"...","events":[{"label":"...","location_text":"verbatim location substring or null"}]}. Use JSON null when absent. Return [] for no events. Preserve repeats. Use date +%s.%N at start and end to report elapsed tool-inclusive seconds and count. No other edits.
