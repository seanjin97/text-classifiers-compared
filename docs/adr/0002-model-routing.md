# 0002 · When to add model routing

**Proposed for review** · [Roadmap](../implementation.md) · [Experiment design](0008-distilled-student.md)

- **Starting point** — Use direct Sonnet inference for the pilot. Evaluate Luna as a standalone alternative. One model handles each message, with no training or routing prerequisite.
- **Evidence** — [Synthetic exact match](../../results/summary.json) was 97.65% for Sonnet and 89.55% for Luna. The [distillation experiment](../../reports/distillation-results.md) reached about 84.7% with 17% of messages routed to Sonnet. The simulation does not establish production latency or savings.
- **Trigger** — Consider a student or cascade if measured constraints rule out direct inference or there is a clear operational gain. Verify that every model receiving chat content meets privacy requirements.
- **Evaluation** — Tune thresholds on development chats only. Freeze them before testing. Compare direct, local and routed inference on matched conversations. Include actual escalation, review, tail latency and cost. Accept extra complexity only if the candidate clears the same quality limits.
- **Scope** — Per-chat timeline construction is a separate future task. It can consume validated message events from any qualifying model.
