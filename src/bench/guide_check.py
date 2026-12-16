"""Leave-one-out wiring check using only published guide examples."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from src.eval.records import LABELS, read
from src.eval.pairs import outcome
from src.classical.nearest import run
from src.llm.sonnet import GUIDE

# Locations for the guide's five label rows, in table order within each row.
QUOTES = {
    "PICKED_UP": ["AMK hub", "blk 123", "Jurong Point"],
    "DROPPED_OFF": ["Tampines St 81", None, "blk 45", None],
    "NOT_PICKED_UP_NO_SHOW": [None, None, None],
    "MISSING_NOT_FOUND": [None, "hub", None],
    "RETURNED_CANCELLED": [None, "hub", None],
}


def examples():
    rows = []
    guide = GUIDE.read_text()
    for line in guide.splitlines():
        if line.startswith("| `"):
            label = line.split("`")[1]
            if label not in LABELS:
                continue
            messages = re.findall(r"`([^`]+)`", line.split("|")[-2])
            for text, quote in zip(messages, QUOTES[label], strict=True):
                start = text.index(quote) if quote else None
                span = [start, start+len(quote)] if quote else None
                rows.append(dict(id=len(rows), text=text, events=[dict(label=label, location=span)]))
    negatives = guide.split("Return **no event** for:")[1].split("Edge cases:")[0]
    for text in re.findall(r"`([^`]+)`", negatives):
        if text in LABELS:
            continue
        rows.append(dict(id=len(rows), text=text, events=[]))
    return rows


if __name__ == "__main__":
    from collections import Counter
    from src.classical.nearest import Nearest

    rows = examples()
    counts = Counter()
    for i, row in enumerate(rows):
        model = Nearest(rows[:i] + rows[i+1:])
        events = next(model.predict([row["text"]]))
        counts[outcome(row, {"events": events})] += 1
    print(json.dumps(dict(n=len(rows), positives=sum(bool(r["events"]) for r in rows),
                          outcomes=counts)))
    # Separate fixed split for exercising timing and JSONL output only.
    with TemporaryDirectory() as folder:
        path = Path(folder) / "smoke.jsonl"
        run(rows[::2], rows[1::2], path)
        assert len(read(path)) == len(rows[1::2])
