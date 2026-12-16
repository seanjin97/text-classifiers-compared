# Sonnet 5.5 and GPT-6 Luna inference settings

These settings cover the original 2,000-message extraction benchmark. Both runs used coding agents. **Only Luna has a confirmed effort setting.** Unrecorded values cannot be inferred from speed, model names or current provider defaults.

| Setting | Sonnet 5.5 | GPT-6 Luna |
|---|---|---|
| Result ID | `sonnet55_zeroshot` | `gpt6_luna_codex` |
| Runner | Claude Code subagents | Codex subagents |
| Requested model | `model: sonnet` (alias) | `model: gpt-6-luna` |
| Resolved provider snapshot | Unrecorded | Unrecorded |
| Reasoning effort | Unrecorded | `reasoning_effort: low` explicitly set |
| Thinking mode | Unrecorded, including whether adaptive or disabled | No separate thinking toggle supplied. Low effort does not establish that reasoning was disabled. |
| Thinking budget, maximum output tokens | Unrecorded | No explicit overrides recorded. Effective limits unknown. |
| Temperature, top-p, top-k, seed | Unrecorded | No explicit overrides recorded. Effective values unknown. |
| Context | Prompt restricted the agent to the guide and its input file. Context inheritance unrecorded. | Fresh agents with `fork_turns: none` |
| Successful work units | 8 × 250 messages, two waves of four | 21 × 50, 7 × 100, 1 × 250 messages, up to six agents at once |
| Prompt | [Claude Code instructions](../src/llm/prompt.md) | [Codex template](../reports/codex-pilot.md#full-run-protocol), minor wording and timing variations |
| Invalid predictions | 1 of 2,000 | 0 of 2,000 |
| Exact event and location match | [1,953/2,000 (97.65%)](../results/metrics/sonnet55_zeroshot.json) | [1,791/2,000 (89.55%)](../results/metrics/gpt6_luna_codex.json) |

## What the agents received

- Both used the [labelling guide](labeling-guidelines.md), including its worked examples, plus blinded ID and text rows. No separate training examples, gold labels or fine-tuning. The reports call this zero-shot.
- Each agent wrote JSONL with `id`, `events`, `label` and `location_text` as a verbatim quote or null. Formatting was prompt-driven. The [shared resolver](../src/llm/resolve.py) converted quotes to offsets before [scoring](../src/eval/score.py).
- The [API demo](../demo.py) separately sets `claude-sonnet-5-5`, a 2,048-token output limit and JSON Schema for one message. Those settings apply only to the demo.

## Batch and timing evidence

| Test slice | Messages | Sonnet jobs | Luna jobs |
|---|---:|---|---|
| Held-out templates | 1,000 | 4 × 250 | 4 × 100 + 12 × 50 |
| Natural chat | 500 | 2 × 250 | 3 × 100 + 4 × 50 |
| Hard contrasts | 500 | 2 × 250 | 1 × 250 + 5 × 50 |

- Counts describe messages assigned to agents. One agent may make several model calls. Sonnet's [timing records](../results/raw/sonnet55/timing/) and [speed summary](../results/speed/sonnet55_zeroshot.json) show actual concurrency. The eight-way plan in ADR 0006 differed from execution.
- Luna job counts come from the original Codex launch history. The [run notes](../docs/replay.md#local-training-and-replay) record smaller retries after empty jobs. Frozen outputs combine successful jobs per slice. The 42-message pilot and five timing probes per model are excluded from accuracy.
- The 8.10-point gap compares two complete runs. Different prompts, agent environments and batching limit attribution to model capability or effort. Half the test messages were Sonnet-written. Agent wall time includes tool use and cannot establish direct API latency.
- [Replay instructions](../docs/replay.md#local-training-and-replay) reproduce scores from frozen predictions. Exact regeneration would require the original model snapshots, agent versions, effective settings and per-call traces.
