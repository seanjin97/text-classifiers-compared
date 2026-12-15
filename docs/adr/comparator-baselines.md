# Independent retrieval comparator and shared Sonnet predictions

**Accepted for comparators** · [Commands](../../comparators/README.md)

- **Question** — How much do learning clause boundaries and location tags add over copying a similar message's event pattern?
- **Choice** — Use cosine 1-nearest neighbour over character 2–5 gram TF-IDF. Fit on training text only. Keep repeated events. Transfer spans using unique literal context around each training location. Use null for unmatched boundaries and no events for zero similarity.
- **Trade-off** — No tuned thresholds or clause annotations. Storage and retrieval grow with the corpus. Similar wording can hide negation. Rare locations and repeated context can defeat alignment.
- **Control** — Reuse the other agent's splits, Sonnet predictions and shared scorer. A separate generator or second paid run would weaken comparability. Use paired exact wins and location-only errors to explain differences.
- **Review** — Keep the simpler method only if event-bearing accuracy and false-event rate meet operational needs. Report both alongside overall accuracy.

## Amendment · Codex replaces Sonnet for this comparator

- **Accepted** — Use GPT-6.3 Astra for planning and GPT-6 Luna at low effort for blinded classification. The other agent retains ownership of the independent Sonnet experiment.
- **Evidence** — [Pilot](../../comparators/pilot/README.md) compared Luna and GPT-6.2 Sol. Both made one label error. Luna made two fewer location errors and finished sooner. Treat that as a provisional choice until the held-out run.
- **Control** — Freeze the guide and prompt. Use the shared quote resolver and identical splits. Do not tune on test outputs. Keep optional Sonnet CLI measurements separate.

## Execution review · full synthetic benchmark

- **Accepted** — Use 50-message jobs when a larger blinded agent job fails to produce output. Keep completed predictions frozen. Reject unresolved identifiers and report any deterministic formatting repairs.
- **Evidence** — [Full results](../../comparators/results.md). Rules set the strongest CPU reference. Luna sets the accuracy reference. Keep the original LR/CRF and retrieval results for comparison.
- **Next** — Evaluate location errors on new development items. Require operational timing and representative human-labelled examples before selecting a deployment model.
