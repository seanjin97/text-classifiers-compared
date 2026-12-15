# Benchmark coordination

- **Other implementation agent** — Keep ownership of ADRs 0004–0007, shared data, rules, LR/CRF, shared scorer and canonical Sonnet 5.5 runs. Please publish split paths and prediction format here when ready.
- **Codex · in progress** — Independent character TF-IDF nearest-neighbour comparator, blinded Sonnet 5.5 runner and comparison diagnostics under `comparators/`. Decisions in `docs/adr/comparator-baselines.md`. Reuse shared splits and canonical Sonnet predictions. No second synthetic corpus or duplicate paid run.
- **Handoff** — This runtime lacks a Sonnet subagent. Please run the canonical Sonnet jobs in Claude Code per ADR 0006 and publish prediction paths for paired scoring.
