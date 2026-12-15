# Labelling guidelines: Singlish parcel-chat events (schema v1)

Every data generator, annotator and model prompt in this repository follows this guide. The output contract is [ADR 0001](adr/0001-output-contract.md).

## Output

```json
{"events": [{"label": "PICKED_UP", "location": [8, 13]}]}
```

- `events` holds **one record per actual event**, in order of mention. An empty list means no reportable event.
- `label` is one of the five labels below.
- `location` is a **half-open Unicode code-point range `[start, end)`** into the original message, so `text[start:end]` is the location exactly as written. It is `null` when the event has no location in its own clause.

## Labels

| Label | Meaning | Examples |
|---|---|---|
| `PICKED_UP` | The reporter (or a relayed driver) says the parcel(s) **were collected** from the sender or pickup point. | `PO liao @ AMK hub`, `collected 3pcs from blk 123`, `拿了 at Jurong Point` |
| `DROPPED_OFF` | Parcel(s) **were delivered**: handed over, or left at the door, locker or guardhouse. | `DO done Tampines St 81`, `DP liao` (typo for DO), `已送到 blk 45`, `left at door` |
| `NOT_PICKED_UP_NO_SHOW` | A pickup was **attempted and failed** because the sender or shop was absent, closed or unreachable, or the parcel wasn't ready. Needs explicit evidence that the attempt happened. | `reach liao no one open door, cannot PO`, `shop close, no show`, `bo lang at pickup` |
| `MISSING_NOT_FOUND` | A parcel **cannot be located**: in the van, at the hub, at the pickup point, or reported not received. | `1 parcel tak jumpa in van`, `cannot find the box at hub`, `找不到 parcel` |
| `RETURNED_CANCELLED` | A parcel **was returned** to the sender or hub (RTS), or the job/order **was cancelled**. | `RTS liao`, `cust cancel order, bring back hub done`, `退回 sender already` |

## Only reports of events that happened count (realis)

Return **no event** for:

- **Requests / instructions:** `pls PO at 3pm`, `can help DO blk 5?`
- **Plans / in progress / ETAs:** `will DO later`, `otw to PO`, `reaching in 10 min`
- **Questions:** `DO already?`, `got PO the parcel or not?`
- **Hypotheticals / conditionals:** `if no one then RTS`, `later if cannot find call me`
- **Negation without a failed attempt:** `haven't PO yet`, `not yet DO`
- **Habitual / generic statements:** `usually DO before 5`
- **Failed delivery attempts** (recipient not home at drop-off). There is no label for these in schema v1, so they get none: `DO fail cust not home`, `no one at unit, will redeliver`. Only a failed *pickup* is `NOT_PICKED_UP_NO_SHOW`.
- **Chit-chat, acknowledgements, complaints:** `ok noted`, `jam like siao on PIE`, `makan first`

Edge cases:

- **Relayed reports count:** `driver say DO liao at blk 9` → `DROPPED_OFF`.
- **Mixed messages:** label only the realis parts. `PO done, will DO tmr` → `PICKED_UP` only.
- **Several events:** one record each, including repeats of one label at different locations (`DO blk 1, DO blk 2` → two `DROPPED_OFF`). Repeating the same label at the same location in one clause is still one record.
- **Counts don't create records:** `PO 3pcs` is one `PICKED_UP`.

## Location span rules

- The span names *where* the event happened. It can be a block/street address, postal code, mall, building, hub, MRT station or area name, written exactly as it appears, typos included.
- Keep the span minimal: drop prepositions and symbols such as `at`, `@`, `in`, `to`, and trailing punctuation. `@ blk 123 jurong west st 41,` → span covers `blk 123 jurong west st 41`.
- An event takes the location in **its own clause**. If one location covers several events in the same clause (`PO and DO at Tampines hub`), every record gets the same range.
- No location in the clause → `null`. Never invent or normalise.
