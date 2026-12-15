# Qwen CPU classification baseline

**Accepted for evaluation** · [Results and replay](../../comparators/qwen/README.md)

- **Decision** — Run Qwen2.5-0.5B-Instruct Q4_K_M locally. Score six single-token choices. Compare the best choice and a logistic multi-label layer with character LR on equal labelled data.
- **Reason** — A small quantized model fits two CPU cores without hosted requests. Reading token scores removes JSON decoding overhead.
- **Trade-off** — This tests label sets only. A single-choice prompt provides limited evidence for simultaneous events. Preserve extraction metrics separately.
- **Outcome** — Retain rules for the CPU benchmark. This configuration loses on exact sets and false alarms. For a follow-up, compare a fine-tuned multi-label encoder on the same transfer split as the distilled student.
