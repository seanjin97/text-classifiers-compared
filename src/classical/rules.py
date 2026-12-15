"""Zero-training rules baseline (ADR 0005 "also measured").

Per clause: lexicon match per label -> realis suppression (request, plan, question,
conditional, negation, habitual, failed-delivery cues) -> one event per surviving label,
carrying the first regex/gazetteer location found in the clause (or null).

    python3 -m src.classical.rules predict --test data/test_*.jsonl --out results/predictions/rules.jsonl
"""
from __future__ import annotations

import argparse
import re

from src.classical.common import read_many, write_predictions
from src.classical.text import first_location, split_clauses

LABELS = ("PICKED_UP", "DROPPED_OFF", "NOT_PICKED_UP_NO_SHOW", "MISSING_NOT_FOUND", "RETURNED_CANCELLED")

# Latin patterns are matched case-insensitively with word boundaries; Chinese by substring.
LEXICON = {
    "PICKED_UP": [
        r"\bp\.?o\.?\b", r"\bpu\b", r"\bp/u\b", r"\bpick(?:ed)?[\s-]?up\b", r"\bpicked\b", r"\bcollect(?:ed)?\b",
        r"\bcollcted\b", r"\bgot (?:the )?(?:parcel|box|item)s? from\b", r"\bpo-?ed\b",
        r"拿了", r"拿到", r"收了", r"取了", r"取件", r"收到件",
    ],
    "DROPPED_OFF": [
        r"\bd\.?o\.?\b", r"\bdp\b", r"\bd/o\b", r"\bdrop(?:ped)?[\s-]?off\b", r"\bdropped\b", r"\bdeliver(?:ed)?\b",
        r"\bdelivred\b", r"\bdeliverd\b", r"\bdelivary\b", r"\bleft (?:it |them )?(?:at|with|in)\b",
        r"\bhanded over\b", r"\bplaced at\b", r"\bkept at\b",
        r"已送到", r"送到", r"送了", r"派了", r"放在",
    ],
    "NOT_PICKED_UP_NO_SHOW": [
        r"\bno[\s-]?show\b", r"\bshop (?:is |already )?clos(?:e|ed)\b", r"\bbo lang\b",
        r"\bsender (?:not (?:around|there|in|home)|no (?:answer|reply)|(?:cannot|can't) (?:reach|contact))",
        r"\b(?:parcel |item )?not ready\b", r"\b(?:cannot|can't|cant) (?:reach|contact) (?:sender|shop)\b",
        r"\b(?:no one|nobody) (?:open|answer|at (?:pickup|shop))", r"没人开门", r"关门", r"没人",
    ],
    "MISSING_NOT_FOUND": [
        r"\btak jumpa\b", r"\bx jumpa\b", r"\b(?:cannot|can't|cant|unable to|couldn't|can not) (?:find|locate)\b",
        r"\bmissing\b", r"\blost\b", r"\bnot found\b", r"\bhilang\b", r"\bnot received\b", r"\bcant see\b",
        r"找不到", r"不见了", r"找不着", r"丢了",
    ],
    "RETURNED_CANCELLED": [
        r"\brts\b", r"\breturn(?:ed|ing)?\b", r"\bcancel(?:l?ed)?\b", r"\bbring(?:ing)? back\b", r"\bbrought back\b",
        r"\bbawa balik\b", r"\brtn\b", r"\bsend back\b", r"\bsent back\b",
        r"退回", r"取消", r"退件",
    ],
}

# Realis cues.  Each suppresses events in the clause.
REALIS_CUES = {
    "request": [r"\bpls\b", r"\bplz\b", r"\bplease\b", r"\bkindly\b", r"\bcan (?:you|u|help|someone)\b",
                r"\bhelp (?:me )?(?:to )?\b(?:po|pu|do|dp)\b", r"\bneed (?:you |u )?to\b", r"\bmust\b",
                r"\bshould\b", r"\bremember to\b", r"\bhelp to\b", r"麻烦", r"请", r"帮我"],
    "plan": [r"\bwill\b", r"\bwil\b", r"\bgonna\b", r"\bgoing to\b", r"\botw\b", r"\bon (?:the|my) way\b",
             r"\blater\b", r"\btmr\b", r"\btomorrow\b", r"\btonight\b", r"\breaching\b", r"\beta\b",
             r"\babout to\b", r"\bsoon\b", r"\bwill be\b", r"明天", r"等下", r"待会", r"稍后", r"\bnext (?:day|trip)\b"],
    "question": [r"\?", r"？", r"\bor not\b", r"吗", r"\bhas (?:it )?been\b.*\?"],
    "conditional": [r"\bif\b", r"\bunless\b", r"\bin case\b", r"\bonce\b", r"\bwhen\b", r"如果", r"万一"],
    "negation": [r"\bnot\b", r"\bhaven'?t\b", r"\bhasn'?t\b", r"\bdidn'?t\b", r"\bnever\b", r"\byet\b",
                 r"\bcannot\b", r"\bcan'?t\b", r"\bcant\b", r"\bunable\b", r"\bbelum\b", r"\bnot yet\b",
                 r"还没", r"没有", r"未"],
    "habitual": [r"\busually\b", r"\balways\b", r"\bnormally\b", r"\bevery ?day\b", r"\bsometimes\b", r"\btypically\b",
                 r"通常", r"每天", r"一般"],
    "failed_delivery": [r"\bfail(?:ed)?\b", r"\bunsuccessful\b", r"\bnot home\b", r"\bno one (?:at|home|in)\b",
                        r"\bnobody (?:home|at)\b", r"\bre-?deliver", r"\bcust(?:omer)? (?:not|no) (?:home|in|around|there|answer)\b",
                        r"\battempt(?:ed)?\b", r"没人在家", r"不在家"],
}
# Negation does not apply to labels whose lexicon is itself a negative statement.
NEG_EXEMPT = {"NOT_PICKED_UP_NO_SHOW", "MISSING_NOT_FOUND"}
# Explicit failed-pickup evidence beats the failed-delivery / negation cues.
_STRONG_NS = [re.compile(p, re.I) for p in (r"\bno[\s-]?show\b", r"\bshop (?:is |already )?clos", r"\bbo lang\b",
                                                  r"\bsender\b", r"关门", r"没人开门")]

_LEX = {l: [re.compile(p, re.I) for p in ps] for l, ps in LEXICON.items()}
_CUE = {k: [re.compile(p, re.I) for p in ps] for k, ps in REALIS_CUES.items()}
_PICK_CTX = re.compile(r"\b(?:po|pu|p/u|pick ?up|pickup|collect)\b|取件|拿", re.I)


def _first_pos(clause: str, label: str) -> int | None:
    pos = [m.start() for rx in _LEX[label] if (m := rx.search(clause))]
    return min(pos) if pos else None


def classify_clause(clause: str) -> list[str]:
    """Labels reported by one clause, in order of mention, after realis suppression."""
    hits = {l: _first_pos(clause, l) for l in LABELS}
    hits = {l: p for l, p in hits.items() if p is not None}
    strong_ns = "NOT_PICKED_UP_NO_SHOW" in hits and (
        any(rx.search(clause) for rx in _STRONG_NS) or bool(re.search(r"no one|nobody", clause, re.I)))
    if "NOT_PICKED_UP_NO_SHOW" in hits:
        hits.pop("PICKED_UP", None)  # "cannot PO" belongs to the no-show
    active = {k for k, rxs in _CUE.items() if any(rx.search(clause) for rx in rxs)}
    out = []
    for l, p in sorted(hits.items(), key=lambda x: x[1]):
        if active & {"request", "plan", "question", "conditional", "habitual"}:
            continue
        if "negation" in active and l not in NEG_EXEMPT:
            continue
        if "failed_delivery" in active and not (l == "NOT_PICKED_UP_NO_SHOW" and strong_ns):
            continue
        out.append(l)
    return out


def predict_events(text: str) -> list[dict]:
    events = []
    for s, e in split_clauses(text):
        labels = classify_clause(text[s:e])
        if labels:
            loc = first_location(text, s, e)
            new = [{"label": l, "location": loc} for l in labels]
            # a no-show restated in the next clause ("shop close, no show at X") is one event
            if (new and new[0]["label"] == "NOT_PICKED_UP_NO_SHOW" and events
                    and events[-1]["label"] == "NOT_PICKED_UP_NO_SHOW" and events[-1]["location"] is None):
                events.pop()
            events += new
    return events


class Predictor:
    def __init__(self, model_dir: str | None = None):
        pass

    def predict(self, text: str) -> list[dict]:
        return predict_events(text)

    def predict_batch(self, texts: list[str]) -> list[list[dict]]:
        return [predict_events(t) for t in texts]

    def model_paths(self) -> list[str]:
        return []


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = read_many(a.test)
    write_predictions(a.out, [r["id"] for r in rows], Predictor().predict_batch([r["text"] for r in rows]))
    print(f"rules: wrote {len(rows)} predictions -> {a.out}")


if __name__ == "__main__":
    main()
