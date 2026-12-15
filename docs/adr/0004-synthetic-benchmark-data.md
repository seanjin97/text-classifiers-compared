# 0004 · Build a 10,000-message synthetic benchmark with held-out templates and a held-out generator

**Accepted** (2026-12-16) · [Labelling guide](../labeling-guidelines.md) · [ADR 0003](0003-evaluation.md)

- **Context**: no public dataset covers Singlish courier-driver chat ([review](../../reports/Singlish%20parcel%20chat%20classifier%20review.md)), and the user has no real messages. Random splits of template data reward memorisation.
- **Decision**: 10,000 messages in JSONL, built in parallel by Sonnet 5.5 agents.
  - `train` 7,500 and `dev` 500 come from a seeded **programmatic generator**. Labels and spans are known exactly.
  - `test` has 2,000 messages: 1,000 programmatic messages from **template families and location values never seen in train or dev**, plus 1,000 **written directly by two separate Sonnet agents** (500 natural driver chat, 500 hard contrast cases). That second half is a held-out generator. It is never used for training, tuning or prompts.
  - Template families and location pools are partitioned into disjoint train, dev and test groups. Test-split `template_id`s never appear in train.
- **Coverage**: acronyms (PO/DO/RTS), typos (DP, PU, delivred), Malay/Hokkien words, Chinese characters, multi-event messages, every realis decoy type from the labelling guide (requests, plans, questions, conditionals, negation, failed delivery), chit-chat, relayed reports, and events with no location. Each message lists its phenomena in `meta.phenomena`, so results can be broken down by slice.
- **Record format**: `{"id","text","events":[{"label","location":[s,e]|null}],"meta":{"split","source","template_id","phenomena":[],"event_clauses":[[s,e],...]}}`. `event_clauses[i]` is the character range of the clause that evidences event `i`. A validator checks labels, span bounds, and that clause ranges contain their location.
- **Trade-off**: the LLM-written slice and the LLM classifier ([ADR 0006](0006-llm-baseline.md)) come from the same model family. Same-family bias is a known risk, so programmatic and LLM-written test results are always reported separately. All numbers are synthetic evidence only, and a real anchor set is still required ([ADR 0003](0003-evaluation.md)).
