# Text cleaning and tokenisation

**Keep the original message as the source for locations.** The current pipelines use different tokenisers and feature transformations. No shared experiment has isolated the accuracy impact of cleaning across models.

## What runs today

Verified against [the implementation snapshot](https://github.com/seanjin97/text-classifiers-compared/tree/9b12a0b990b2d111795cb059b2b8d37c86af2f68). Raw input means the application passes the original message through. The model still tokenises it.

| System | Training and inference behaviour |
|---|---|
| [Sonnet and Luna](inference-config.md) | Blinded ID and original text. Native tokenisation inside each agent. The resolver looks up verbatim quotes in the original text. No task-specific training. |
| [Qwen](../comparators/qwen/infer.py) | The GGUF model tokenises the original message separately from the fixed prompt. The optional logistic layer learns from answer scores. This benchmark measures label sets only. |
| [Rules](../src/classical/rules.py) | Clause splitting, case-insensitive Latin patterns, known abbreviations and typo variants, event cues and location patterns. No model fitting. |
| [TF-IDF + logistic regression](../src/classical/tfidf_crf.py) | Lowercased word unigrams and bigrams, plus character 3–5 grams within word boundaries. Same feature extraction at training and inference. The [distilled variant](adr/0008-distilled-student.md) also aligns teacher events to training clauses. |
| [CRF location tagger](../src/classical/text.py) | A separate regex tokeniser keeps offsets, recognises units such as `#02-13`, and splits common Chinese characters individually. Features include case, shape, affixes, neighbours and address cues. |
| [Nearest neighbour](../comparators/nearest.py) | Whole-message TF-IDF with lowercased character 2–5 grams. Literal context around a matched training address guides span transfer. |
| [mT5 students](../src/distill/mt5_student.py) | Native SentencePiece tokenisation and a reduced vocabulary built using train and development text and targets. Unretained pieces fall back to character spelling. Training also spells out 15% of eligible pieces, consistently in source and target. Inference omits this random augmentation. |

[Transfer-set deduplication](../src/distill/build_transfer.py) lowercases text, collapses whitespace and masks digits to detect overlap. Those comparison keys are separate from model inputs.

## Evidence from mT5

- [ADR 0008](adr/0008-distilled-student.md) reports 329 invalid outputs in 2,000 messages when an early gold-trained model replaced unseen pieces with `unk`. It struggled to copy unfamiliar town names.
- After the character fallback and training changes, [final gold-trained mT5](../results/metrics/mt5_gold.json) had 18 invalid outputs (0.90%). [Distilled mT5](../results/metrics/distil_mt5.json) had 2 (0.10%).
- These are different runs. The counts show why copying deserves a regression test. They do not isolate tokenisation from training changes or establish a general benefit from rewriting chat.

## Preserve the evidence

Input example — `brooo PO liaooo @ blk123 jurong west st41, tmr den DO can anot??`

- Preserve the message byte-for-byte. Score location spans as half-open Unicode code-point offsets per [ADR 0001](adr/0001-output-contract.md).
- On a separate feature view, try matching `liaooo` to `liao`, `tmr` to `tomorrow`, and `blk123` to `blk` + `123`. Retain a mapping back to each original character range.
- Expected interpretation is a completed pickup at `blk123 jurong west st41`. The later drop-off is a question. Treat `PO` as a pickup cue. Expanding it to “picked up” would inject completion into requests such as `pls PO`.
- Preserve negation, tense, punctuation, Chinese characters, digits and unit numbers. Avoid global stopword removal, stemming, spelling correction and address rewriting. Route ambiguous span mappings for review.

## Proposed experiment

Start with the clause classifier and CRF. Hold the training rows, labels, model family, seeds and evaluation protocol fixed. Refit learned features on training data only. Apply the same deterministic transform at inference. Compare each row with its named parent.

| Run | Parent | Change |
|---|---|---|
| A | — | Existing pipeline, including its native tokenisation and lowercasing |
| B | A | Unicode NFC and whitespace normalisation within clauses |
| C | B | Protect abbreviations such as `P/U` and `D/O` before slash splitting. Test mixed Chinese and Latin boundaries. |
| D | C | Add neutral acronym aliases without asserting completion |
| E | D | Add training-derived Singlish, typo and repeated-letter variants |
| F | E | Combine original and normalised feature channels |
| G | F | Add address-aware boundaries and digit masking in classifier features only. Keep CRF text intact. |

- **Development** — Learn any dictionaries from training only. Tune thresholds on dev under the same policy. Test pairs such as `DO done` vs `DO done?`, `not yet PO` vs `PO liao`, repeated locations, unit numbers and mixed scripts. Remove one change at a time from the best combination to check interactions.
- **Held-out evaluation** — Freeze the selected pipeline. Compare it with A on matching IDs. Report whole-message exact match, label macro-F1, strict event F1, span F1, false events, invalid outputs and paired 95% intervals. Break down by source, unseen templates and noise type. Follow the [split audit](../comparators/distill/README.md) for sensitivity checks.
- **Cost** — Include preprocessing in batch-one p50/p95 latency. Track throughput, token counts and billed cost where available.
- **Decision** — Keep the simplest change that improves exact match without unacceptable regressions in false events, span fidelity or latency. Agree tolerances before test scoring. Validate on independently labelled driver messages before deployment.
