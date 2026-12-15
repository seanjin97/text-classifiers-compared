# 0007 · Metrics, statistics and speed protocol

**Accepted** (2026-12-16) · [Roadmap scorecard](../implementation.md#scorecard-and-release-checks)

- **Accuracy**: one shared scorer (`src/eval/score.py`) scores every system's JSONL predictions.
  - **Primary**: whole-message exact match. Event records are compared as an unordered multiset of (label, span), with duplicate counts honoured. Reported overall and for event-bearing messages.
  - **Event F1**: computed *strict* (label plus exact span, `null` matches only `null`), *lenient* (label plus span token overlap ≥ 0.5) and *label-only* (multiset of labels).
  - **Per-label**: precision, recall and F1, with micro and macro F1. **Location span F1** is computed on its own.
  - **False-event rate**: the share of realis-decoy and chit-chat messages that produced any event. **No-show recall** is tracked separately.
  - **Slices**: source (programmatic vs LLM-written), plus every `meta.phenomena` tag.
- **Statistics**: 95% bootstrap intervals (1,000 resamples) and a paired bootstrap for system differences. Resampling is clustered by `template_id`; for LLM-written items each message is its own cluster.
- **Validity**: invalid JSON, an unknown label or an unresolvable span counts as a wrong message. Invalid output is never treated as an empty prediction.
- **Speed (local)**: on this container's 4-core CPU, measure training time, then batch-1 latency (p50/p95/p99 over all 2,000 test messages after 50 warm-up calls), then batched throughput (msgs/s), plus model size on disk.
- **Speed (LLM)**: per-batch wall-clock msgs/s, plus single-message probe latency ([ADR 0006](0006-llm-baseline.md)). Reported in a separate column because the protocol differs.
- **Cost**: CPU-seconds per 1k messages for local models; estimated USD per 1k messages for the LLM.
