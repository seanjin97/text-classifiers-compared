# 0001 · Keep event and location together

**Proposed** · [Roadmap](../implementation.md)

- **Problem** — Independent label and location lists lose the pairing when a message reports several events.
- **Decision** — Return one record per actual event. Use the five [repository labels](../../README.md). Keep repeated labels and order records by mention.
- **Grounding** — Store location as a half-open Unicode code point range in the original message. Use null when absent. Validate ranges and compare extracted text with the source.
- **No event** — Return an empty list for plans, questions, requests and habitual statements. Require explicit evidence of a failed attempt for a no-show. “Haven't picked up yet” alone is insufficient.
- **Uncertainty** — Put unresolved cases in a separate review queue. Never count errors or abstentions as empty predictions.
- **Trade-off** — More annotation work. A label-only classifier needs a separate linker. Revisit the wire format when the benchmark schema lands.

| Input | Expected JSON |
|---|---|
| `pls PO at Bedok` | `{"events":[]}` |
| `PO done` | `{"events":[{"label":"PICKED_UP","location":null}]}` |
| `PO done Bedok, DO done Jurong` | `{"events":[{"label":"PICKED_UP","location":[8,13]},{"label":"DROPPED_OFF","location":[23,29]}]}` |
