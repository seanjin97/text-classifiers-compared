# 0005 · Classical baseline: clause splitter + TF-IDF logistic regression + CRF location tagger

**Accepted** (2026-12-16) · [Roadmap](../implementation.md)

- **Context**: the roadmap's CPU baseline is word 1–2-gram plus char 3–5-gram TF-IDF with one-vs-rest logistic regression. A message-level label set cannot express repeated labels or event–location pairing ([ADR 0001](0001-output-contract.md)).
- **Decision**: a three-stage pipeline in scikit-learn and sklearn-crfsuite, CPU only.
  1. **Rule clause splitter**: split on `,` `;` newlines, `then`, `and`/`&` before an event cue, `/`, `|`, and `.`.
  2. **Clause classifier**: TF-IDF (word 1–2 + char_wb 3–5) into one-vs-rest logistic regression with `class_weight="balanced"`. Per-label thresholds are tuned on `dev`. It is trained on clauses, using `meta.event_clauses` to assign gold labels.
  3. **Location tagger**: a linear-chain CRF with BIO tags over tokens with character offsets. Features cover lowercase form, shape, digits, affixes, a small gazetteer of address cues (blk, st, ave, rd, hub, mall, mrt, #xx-xx) and neighbouring tokens.

  Each predicted label in a clause becomes one record, carrying the first location span tagged in that clause, or `null`.
- **Also measured**: a **zero-training rules baseline** (acronym and typo lexicon, realis cue rules, regex locations), as the traditional lower bound.
- **Rejected for this round**: fastText, spaCy, fine-tuned encoders and SetFit. They are the next step in the roadmap, not the minimal classical reference.
- **Trade-off**: clause splitting errors propagate to pairing, and the CRF only sees synthetic location styles.
