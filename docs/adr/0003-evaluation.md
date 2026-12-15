# 0003 · Separate synthetic testing from release evidence

**Proposed** · [Roadmap](../implementation.md) · [Methodology](../../research_notes/Singlish%20parcel%20chat%20classifier%20review/synthetic_eval_methodology.md)

- **Context** — No dataset in the review covers the full task. Random splits can reward memorising templates.
- **Decision** — Group paraphrases by source template and real messages by conversation before splitting. Deduplicate across splits. Hold out a generator when possible.
- **Anchors** — Reserve 100–300 native-written or anonymised real examples as an initial independent check. Double-label, report per-label agreement and adjudicate disagreements. Keep them out of prompts, training and threshold selection.
- **Coverage** — Include typos, mixed scripts, multiple events, rare failures and unrelated chat. Pair identical locations and verbs with different intent. Report synthetic and anchor results separately.
- **Trade-off** — Rare classes may have wide intervals. Expand weak slices before claiming a win. Refresh the holdout if error analysis informs training. Require a representative shadow sample before automatic actions.
