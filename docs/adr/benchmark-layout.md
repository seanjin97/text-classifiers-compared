# Shared benchmark layout

**Accepted** · [Replay guide](../replay.md)

- Group code by function in `src/`. Keep tests in `tests/` and orchestration in `scripts/`. Preserve the existing classical, LLM, distillation, evaluation and timing packages.
- Store frozen model outputs in `results/raw/`, resolved events in `results/predictions/`, scores in `results/metrics/` and timings in `results/speed/`. Build the extraction summary from those scores.
- Maintain a single [extraction report](../../reports/benchmark-results.md). Keep [distillation](../../reports/distillation-results.md) and [label-only classification](../../reports/qwen-results.md) separate because they answer different questions.
- Existing benchmark split paths remain stable. Old comparator commands move to module entry points listed in the replay guide.
