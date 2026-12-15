# 0006 · LLM baseline: Claude Sonnet 5.5, zero-shot, run as Claude Code subagents

**Accepted** (2026-12-16)

- **Context**: the user chose Sonnet 5.5 to stand in for a fast LLM or a modern classifier LLM. There is no API key in this environment. The LLM runs as Claude Code subagents with `model: sonnet`.
- **Decision**:
  - **Prompting**: zero-shot. The only instructions are the [labelling guide](../labeling-guidelines.md), with its example rows, and the output contract. No test messages or training examples go into the prompt.
  - **Inputs**: each agent receives only `id` and `text` (gold labels are never in its inputs) in batches of 250, and 8 agents run in parallel over the 2,000 test messages.
  - **Locations**: the model returns each location as a **verbatim quote**, and code resolves it to a `[start, end)` offset (first occurrence in the text). An unresolvable quote counts as a miss.
  - **Timing**: each agent records wall-clock start and end (`date +%s.%N`), which gives msgs/s per batch. Separate **single-message probes** (5 agents, one message each) estimate batch-1 latency.
  - **Cost**: estimated from token counts (≈ characters / 4) at Sonnet 5.5 list prices.
- **Trade-off**: subagent timings include agent start-up and tool overhead. They are **not** API latency: they are an upper bound and are labelled as such. A direct API run (with the OpenRouter or Anthropic key) is the follow-up for production-grade latency, cost and JEV / Microsoft-Decision-1.
