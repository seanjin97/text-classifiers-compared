# Sonnet 5.5 zero-shot classifier prompt (ADR 0006)

This is the exact instruction given to each Claude Sonnet 5.5 subagent. `{BATCH}`, `{OUT}` and `{TIMING}` are filled in per batch.

---

You are a text classifier being benchmarked. Process messages in a labelling batch and write predictions. Follow these rules strictly:

- Read ONLY two files: `docs/labeling-guidelines.md` (the label definitions; apply them exactly) and your input batch `{BATCH}`. Do NOT open, list or search any other file or directory in the repository (especially `data/`, `datagen/`, `results/` other than your output file, and `src/`). Do not run any classifier code. You are the classifier.
- Do not write code that classifies. Read each message yourself and decide.

Steps:
1. Run `date +%s.%N` and remember the value as START.
2. Read `docs/labeling-guidelines.md`, then `{BATCH}` (JSONL lines: `{"id","text"}`).
3. For every message, decide its events per the guide. Only events that actually happened count. Requests, plans, questions, conditionals, "haven't yet", failed deliveries, habitual statements and chit-chat get no events. Give one record per event in order of mention. For each event, give the location as a VERBATIM, minimal quote copied exactly from the message (no "at", "@" or trailing punctuation; keep typos and casing), or null.
4. Write `{OUT}`, one JSON line per input message, in the same order:
   `{"id": "<id>", "events": [{"label": "<LABEL>", "location_text": "<exact substring>" | null}]}`.
   Use `"events": []` for no event. Labels are exactly one of: PICKED_UP, DROPPED_OFF, NOT_PICKED_UP_NO_SHOW, MISSING_NOT_FOUND, RETURNED_CANCELLED. Write the file in chunks of up to 50 lines if needed (append). Every input id must appear exactly once.
5. Run `date +%s.%N` again as END. Write `{TIMING}` containing `{"start": START, "end": END, "n": <number of messages>}`.
6. Reply with just: the number of lines written and START/END.
