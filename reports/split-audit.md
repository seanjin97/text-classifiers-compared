# Distillation split audit

[Snapshot 3e2fc06](https://github.com/seanjin97/text-classifiers-compared/tree/3e2fc06) · [Review IDs](../results/distill/split_audit.json) · [Experiment design](../docs/adr/0008-distilled-student.md)

- All 16 blinded batches contain only ID and text. They match the 3,509 transfer training rows and 390 development rows in order. These files contain generator labels. The teacher outputs and student results were pending at this snapshot.
- No ID collisions across transfer, original training and test. No held-out town matches under the shared town regex. No normalized exact or near matches between transfer and test.
- **Development** — 14 near matches to transfer training. One normalized exact and two near matches to original training. That leaves 373 development rows for a sensitivity check.
- **Test** — Six normalized exact and two near matches to original training. That leaves 1,992 rows for a sensitivity check. These matches predate transfer training.
- Keep the 2,000-message comparison. Also replay frozen predictions on the 1,992-row subset. For a routing sensitivity check, fit a second threshold on the 373 development rows at the same target escalation share. Freeze both thresholds before test scoring.
- Matches are review flags. Common short messages can collide. Normalization lowercases, collapses whitespace and replaces each digit with #. Near matches require character 5-gram Jaccard similarity ≥0.8. Paraphrases and shared templates can still pass.

Run from the repository root with `python -m unittest tests.test_split_audit` and `python -m src.eval.split_audit`. The audit reads existing files and never trains a model.
