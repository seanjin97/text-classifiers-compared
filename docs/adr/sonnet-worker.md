# Sonnet worker interface

**Proposed** · [Runbook](../sonnet-worker.md)

- Use a stateless HTTP POST per message. The caller receives a synchronous answer. Container hosting supplies access control and the API key at runtime.
- Pin `claude-sonnet-5-5` and use structured output with the existing five labels. Keep [labelling guidance](../labeling-guidelines.md) in the image so the worker and benchmark share event definitions.
- Return location quotes for the demo. Check each quote against the original text. [ADR 0001](0001-output-contract.md) remains the offline scoring contract. Consumers needing offsets must resolve repeated text in context.
- Fail incomplete calls explicitly. Avoid automatic retries and model fallback to keep one call per valid message and costs visible.
