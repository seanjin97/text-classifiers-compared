# Independent retrieval comparator and shared Sonnet predictions

**Accepted for comparators** · [Commands](../../comparators/README.md)

- **Question** — How much do learning clause boundaries and location tags add over copying a similar message's event pattern?
- **Choice** — Use cosine 1-nearest neighbour over character 2–5 gram TF-IDF. Fit on training text only. Keep repeated events. Transfer spans using unique literal context around each training location. Use null for unmatched boundaries and no events for zero similarity.
- **Trade-off** — No tuned thresholds or clause annotations. Storage and retrieval grow with the corpus. Similar wording can hide negation. Rare locations and repeated context can defeat alignment.
- **Control** — Reuse the other agent's splits, Sonnet predictions and shared scorer. A separate generator or second paid run would weaken comparability. Use paired exact wins and location-only errors to explain differences.
- **Review** — Keep the simpler method only if event-bearing accuracy and false-event rate meet operational needs. Report both alongside overall accuracy.
