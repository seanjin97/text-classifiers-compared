# datagen

Programmatic synthetic data generator for the Singlish parcel-chat benchmark (ADR 0004).

    python3 datagen/generate.py     # stdlib only, deterministic (seed 2026)

Writes `data/train.jsonl` (7,500), `data/dev.jsonl` (500) and `data/test_programmatic.jsonl` (1,000),
then validates them with `records.py` and prints leakage checks, label/phenomena counts and 15 test samples.

## How it works

- `templates.py`: hand-written template families (26 per event label, 8 per decoy type, 18 chit-chat, 4 combo
  families for "PO and DO at X"). A family is a set of surface variants with `{L}` (location), `{n}`, `{t}`, `{m}`.
  Decoys reuse the same verbs and acronyms as event families but get no events.
- Families are partitioned deterministically per category (~70/15/15) into train/dev/test, so every label and
  decoy type is present in every split and test `template_id`s never occur in train/dev.
- `locations.py`: Singapore pools bundled by town (HDB streets, malls, MRT, hubs, industrial, condos, postal
  sectors, area names). Towns are assigned to one split only, so test streets/areas/places/postal sectors never
  appear in train.
- Noise, applied per clause with per-message rates: acronym/typo variants (PU, P.O., DP, D.O., lio, delivred),
  random character typos (may hit locations), casing, particles, Malay/Hokkien words, Chinese phrases.
- Messages join 1-3 clauses with connectors. Text is built by concatenation and offsets are tracked directly
  (location `[s,e)` and `meta.event_clauses`). Multi-event, repeated-label, mixed-realis, relayed and
  no-location cases are generated on purpose; about 35% of messages have no event. Texts are unique across splits
  (collisions are regenerated).
- `meta.template_id` is the family of the first event clause (or first clause if no event); `meta.template_ids`
  lists the family of every clause. Phenomena tags are computed from what was actually emitted.
