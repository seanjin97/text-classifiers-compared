# CLAUDE.md

## Subagent model policy

- When delegating **implementation** work to subagents (writing code, data generators, baselines, benchmark harnesses, charts), use `model: "sonnet"`.
- When subagents are needed for **research or planning** (literature review, verification, design/spec planning, report writing), use `model: "opus"`.

## Repository workflow

- Commit and push checkpoints directly to `main`.
- Clarify requirements with the user before implementing.
