# 0002 · Earn each extra model with a measured gain

**Proposed for review** · [ADR 0008](0008-distilled-student.md) specifies a routing experiment. Production routing remains undecided. Compare against the standalone local and LLM baselines ([ADR 0006](0006-llm-baseline.md)) · [Roadmap](../implementation.md) · [Evidence](../../reports/Singlish%20parcel%20chat%20classifier%20review.md)

- **Context** — Labels may change early. Published studies give little evidence about event-location pairing in Singlish.
- **Start** — A prompted model can return complete events before training data exists. Keep a CPU lexical baseline to measure the value of context.
- **Stable labels** — Test a multilingual encoder on adjudicated examples. Keep the cheaper baseline if it meets the same quality and latency requirements.
- **Routing** — Tune per-label accept and reject thresholds on development data. Escalate uncertain labels, conflicting cues and ambiguous links. Compare against always-local and always-LLM runs.
- **Alternatives** — JEV and Microsoft-Decision-1 can score label questions. Include all questions and a separate location extractor in their cost. Use a full extractor for unresolved spans.
- **Consequence** — A cascade adds calibration work and slower tail requests. Drop it if a single model meets the same constraints at lower cost. Recalibrate after schema or model changes.
