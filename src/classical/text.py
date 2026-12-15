"""Shared text utilities for the classical systems: clause splitter, tokenizer and
regex/gazetteer location extraction.  All offsets are code-point offsets into the
original message (half-open)."""
from __future__ import annotations

import re

# Words that start an event report; used so "and"/"&" only split before an event cue.
EVENT_CUE = (
    r"(?:po|pu|p/u|do|dp|d/o|rts|pick(?:ed)?\s?up|collect(?:ed)?|drop(?:ped)?\s?off|deliver(?:ed|y)?|delivred|"
    r"return(?:ed)?|cancel(?:led|ed)?|no\s?show|cannot|can't|cant|tak|"
    r"拿|收|送|退|取消|找不到)"
)
_SPLIT_PUNCT = re.compile(r"[,;\n/|]|[。，；]|\.(?=\s|$)")
_SPLIT_WORD = re.compile(
    rf"(?:\bthen\b|\bafter that\b|(?:\band\b|&)(?=\s*{EVENT_CUE}(?![a-z])))", re.I)


def split_clauses(text: str) -> list[tuple[int, int]]:
    """Rule-based clause splitter. Returns stripped (start, end) spans, non-empty."""
    cuts = [0]
    seps: list[tuple[int, int]] = []
    for m in _SPLIT_PUNCT.finditer(text):
        seps.append(m.span())
    for m in _SPLIT_WORD.finditer(text):
        seps.append(m.span())
    seps.sort()
    spans, pos = [], 0
    for s, e in seps:
        if s >= pos:
            word = text[s:e].lower().strip()
            left = text[pos:s]
            # keep "PO and DO at X" together so both events share the location
            if word in ("and", "&") and len(left.split()) <= 2 and not _SPLIT_PUNCT.search(left):
                continue
            # keep "if ... then X" together so the conditional cue covers X
            if word == "then" and re.search(r"\b(?:if|unless|in case|when)\b", left, re.I):
                continue
            spans.append((pos, s))
            pos = e
    spans.append((pos, len(text)))
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e))
    return out


# ---------------------------------------------------------------- tokenizer
_TOKEN = re.compile(r"#\d+-\d+|[A-Za-z]+\d*|\d+[A-Za-z]?|[一-鿿]|[^\w\s]|\w+")


def tokenize(text: str, start: int = 0, end: int | None = None) -> list[tuple[str, int, int]]:
    end = len(text) if end is None else end
    return [(m.group(), m.start() + start, m.end() + start) for m in _TOKEN.finditer(text[start:end])]


# ---------------------------------------------------------------- locations
STREET_SUFFIX = ("st", "street", "ave", "avenue", "rd", "road", "dr", "drive", "cres", "crescent", "lane", "ln",
                 "walk", "way", "close", "link", "ring", "central", "view", "park", "bt", "lor", "jalan", "jln")
PLACE_SUFFIX = ("mall", "mrt", "hub", "station", "point", "square", "plaza", "centre", "center", "techpark",
                "interchange", "building", "tower", "towers", "estate", "condo", "industrial", "terminal",
                "market", "hospital", "school", "campus", "warehouse", "depot", "lrt", "airport", "jetty",
                "gardens", "residences", "heights", "hill", "hills", "ville", "city")
GAZETTEER = (
    "tampines", "bedok", "jurong", "woodlands", "yishun", "clementi", "bishan", "punggol", "sengkang", "amk",
    "hougang", "serangoon", "toa payoh", "queenstown", "bukit batok", "bukit merah", "bukit panjang",
    "choa chu kang", "cck", "pasir ris", "paya lebar", "geylang", "kallang", "novena", "orchard", "tiong bahru",
    "ang mo kio", "changi", "tuas", "boon lay", "sembawang", "marsiling", "lavender", "bugis", "chinatown",
    "harbourfront", "telok blangah", "redhill", "ubi", "kembangan", "eunos", "simei", "tanah merah", "buona vista",
    "dover", "holland village", "thomson", "marine parade", "katong", "joo chiat", "kaki bukit", "sin ming",
)
_STOP = set("""at @ in to from the a an liao done already pls please can will later tmr and then or not no cannot
cant can't haven't havent got is are was were by near behind outside inside with for on of my your ok already
pickup pick up po pu do dp rts collected collect delivered delivred cancel cancelled returned parcel parcels pcs pc box item
bring back send sent cust customer sender driver say said driver's bro boss sir lah leh lor one two 3pcs""".split())

_sfx_street = "|".join(sorted(STREET_SUFFIX, key=len, reverse=True))
_sfx_place = "|".join(sorted(PLACE_SUFFIX, key=len, reverse=True))
_gaz = "|".join(sorted((re.escape(g) for g in GAZETTEER), key=len, reverse=True))

_PATTERNS = [
    # block + street words
    re.compile(rf"\b(?:blk|block|blok)\s*\d+[a-z]?(?:\s+(?:[a-z']+\s+){{0,3}}?(?:{_sfx_street})\b(?:\s+(?:{_sfx_street})\b)*(?:\s+\d+[a-z]?)?)?", re.I),
    re.compile(r"\bS\d{6}\b"),
    re.compile(r"\bSingapore\s+\d{6}\b", re.I),
    re.compile(r"#\d+-\d+\b"),
    # <gazetteer name> [place suffix | direction | street suffix + number]
    re.compile(rf"\b(?:{_gaz})(?:\s+(?:{_sfx_place})\b|\s+(?:west|east|north|south|central)\b(?:\s+(?:{_sfx_street})\b(?:\s+\d+[a-z]?)?)?|\s+(?:{_sfx_street})\b(?:\s+\d+[a-z]?)?)?", re.I),
    # up to 2 unknown words + place suffix
    re.compile(rf"\b(?:[A-Za-z']+\s+){{0,2}}(?:{_sfx_place})\b", re.I),
]


def find_locations(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Regex/gazetteer location spans inside text[start:end], sorted, non-overlapping."""
    end = len(text) if end is None else end
    seg = text[start:end]
    cands = []
    for pat in _PATTERNS:
        for m in pat.finditer(seg):
            s, e = m.start(), m.end()
            # strip leading stopwords / cue words from "unknown words + suffix" matches
            while True:
                mm = re.match(r"([A-Za-z@']+)\s+", seg[s:e])
                if mm and mm.group(1).lower() in _STOP and e > s + mm.end():
                    s += mm.end()
                else:
                    break
            cands.append((s, e))
    cands.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    chosen: list[tuple[int, int]] = []
    for s, e in cands:
        if chosen and s < chosen[-1][1]:
            if e > chosen[-1][1] and s <= chosen[-1][0]:
                chosen[-1] = (s, e)
            elif e > chosen[-1][1] and seg[chosen[-1][1]:s].strip() == "" or (e > chosen[-1][1]):
                chosen[-1] = (chosen[-1][0], e)
            continue
        chosen.append((s, e))
    # merge spans separated only by whitespace (e.g. "#05-12 blk 7 ...")
    merged: list[tuple[int, int]] = []
    for s, e in chosen:
        if merged and seg[merged[-1][1]:s].strip() == "":
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s + start, e + start) for s, e in merged if e > s]


def first_location(text: str, start: int, end: int) -> list[int] | None:
    locs = find_locations(text, start, end)
    return [locs[0][0], locs[0][1]] if locs else None


def in_gazetteer_cue(tok: str) -> bool:
    t = tok.lower()
    return t in STREET_SUFFIX or t in PLACE_SUFFIX or t in ("blk", "block", "blok", "singapore") or t in _GAZ_TOKENS


_GAZ_TOKENS = {w for g in GAZETTEER for w in g.split()}
