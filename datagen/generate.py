#!/usr/bin/env python3
"""Programmatic synthetic data generator (ADR 0004). Stdlib only, seed 2026.

    python3 datagen/generate.py
"""
import os
import random
import re
import subprocess
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import locations  # noqa: E402
import records  # noqa: E402
import templates as T  # noqa: E402

SEED = 2026
SIZES = {"train": 7500, "dev": 500, "test": 1000}
OUT = {"train": "train.jsonl", "dev": "dev.jsonl", "test": "test_programmatic.jsonl"}
NO_EVENT_P = 0.35
MULTI_P = 0.22
LABEL_W = {"PICKED_UP": 0.2533, "DROPPED_OFF": 0.2533, "NOT_PICKED_UP_NO_SHOW": 0.12,
           "MISSING_NOT_FOUND": 0.12, "RETURNED_CANCELLED": 0.2534}
COMBO_P = 0.03
CHINESE_MSG_P = 0.16
CONNECTORS = [(", ", 28), (" then ", 10), ("; ", 12), ("\n", 15), (" & ", 10), (" / ", 10), (". ", 15)]

ACRO_RE = re.compile(r"(?<!\w)(PO|PU|DO|DP|RTS|POD|P\.O\.|D\.O\.)(?!\w)")
NATIVE_TYPO_RE = re.compile(r"\b(DP|delivred)\b")
RELAY_RE = re.compile(r"\b(say|says|told)\b")
MALAY_RE = re.compile(r"\b(tak|takde|jumpa|bo lang|sian|buay|abuden|shiok|jialat|siao|orang|makan|"
                      r"hilang|cari|sudah|dah|nanti|sampai|walao|aiyo|alamak)\b", re.I)
CJK_RE = re.compile(r"[一-鿿]")
PART_EVENT = ["lah", "lor", "leh", "liao", "sia", "ah", "hor"]
PART_DECOY = ["lah", "lor", "leh", "sia", "meh", "ah", "hor"]
INTERJ = ["sian", "jialat", "aiyo", "abuden", "buay tahan"]
FILLERS = ["eh ", "boss ", "bro ", "ok ", "hi ", "wah ", "alamak "]
RELAY_PRE = ["driver say ", "ah seng say ", "he say ", "dispatcher say ", "colleague say "]
TIMES = ["3pm", "5pm", "4pm", "10am", "6pm", "tmr", "2pm", "9am", "12pm"]

ZH = [(r"\bpicked up\b", "拿了"), (r"\bcollected\b", "拿了"), (r"\bdelivered\b", "已送到"),
      (r"\bcannot find\b", "找不到"), (r"\bno one\b", "没人"), (r"\bnobody\b", "没人"),
      (r"\breturn(?:ed)? to\b", "退回"), (r"\breturned\b", "退回"), (r"\bcancel(?:led)?\b", "取消"),
      (r"\breach(?:ed)?\b", "到了"), (r"\barrived\b", "到了")]
MS = [(r"\bcannot find\b", "tak jumpa"), (r"\bno one\b", "bo lang"), (r"\bnobody\b", "bo lang"),
      (r"\blater\b", "nanti"), (r"\balready\b", "dah")]
LEX = [(r"\bliao\b", "lio"), (r"\bdelivered\b", "delivred"), (r"\bpicked\b", "pickd"),
       (r"\bcollected\b", "collectd")]


class Family:
    def __init__(self, tid, cat, variants, labels, tag):
        self.tid, self.cat, self.labels, self.tag = tid, cat, labels, tag
        self.variants = variants
        self.with_loc = [v for v in variants if "{L}" in v]


def partition(items, key):
    """Deterministic ~70/15/15 split of a list of families of one category."""
    idx = list(range(len(items)))
    random.Random("partition-" + key).shuffle(idx)
    k = max(1, round(0.15 * len(items)))
    out = {"test": idx[:k], "dev": idx[k:2 * k], "train": idx[2 * k:]}
    return {s: [items[i] for i in sorted(v)] for s, v in out.items()}


def build_families():
    groups = {s: {"events": {}, "combo": [], "decoy": {}, "chat": []} for s in SIZES}

    def mk(prefix, cat, strs, labels, tag):
        return [Family("%s_%02d" % (prefix, i + 1), cat, s.split(" || "), labels, tag)
                for i, s in enumerate(strs)]
    for label, (pre, strs) in T.EVENT_CATS.items():
        for s, fl in partition(mk(pre, label, strs, [label], None), label).items():
            groups[s]["events"][label] = fl
    pre, strs = T.COMBO_CAT
    for s, fl in partition(mk(pre, "COMBO", strs, ["PICKED_UP", "DROPPED_OFF"], None), "COMBO").items():
        groups[s]["combo"] = fl
    for tag, (pre, strs) in T.DECOY_CATS.items():
        for s, fl in partition(mk(pre, tag, strs, [], tag), tag).items():
            groups[s]["decoy"][tag] = fl
    pre, strs = T.CHITCHAT_CAT
    for s, fl in partition(mk(pre, "chitchat", strs, [], "chitchat"), "chitchat").items():
        groups[s]["chat"] = fl
    return groups


# ---------------------------------------------------------------- noise
def char_typo(word, rng):
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap":
        w = word[:i] + word[i + 1] + word[i] + word[i + 2:]
    elif op == "drop":
        w = word[:i] + word[i + 1:]
    else:
        w = word[:i + 1] + word[i] + word[i + 1:]
    return w


def typo_text(text, rate, rng, flags):
    if rate <= 0:
        return text

    def f(m):
        w = m.group(0)
        if rng.random() < rate:
            w2 = char_typo(w, rng)
            if w2 != w:
                flags.add("typo")
                return w2
        return w
    return re.sub(r"[A-Za-z]{4,}", f, text)


def sub_list(text, table, p, rng, flags=None, flag=None):
    for pat, rep in table:
        if rng.random() < p:
            new = re.sub(pat, rep, text, flags=re.I)
            if new != text and flags is not None and flag:
                flags.add(flag)
            text = new
    return text


def noise_piece(text, ctx, rng, flags):
    if not text:
        return text
    if ctx["acr"] and rng.random() < ctx["acr"]:
        if re.search(r"\bPO\b", text):
            text = re.sub(r"\bPO\b", rng.choice(["PU", "P.O."]), text)
        if re.search(r"\bDO\b", text):
            rep = rng.choice(["DP", "D.O."])
            text = re.sub(r"\bDO\b", rep, text)
            if rep == "DP":
                flags.add("typo")
    if ctx["lex"]:
        new = sub_list(text, LEX, ctx["lex"], rng)
        if new != text:
            flags.add("typo")
        text = new
    if ctx["ms"]:
        text = sub_list(text, MS, ctx["ms"], rng)
    if ctx["zh"]:
        text = sub_list(text, ZH, 0.85, rng)
    return typo_text(text, ctx["typo"], rng, flags)


def sample_ctx(rng):
    return dict(
        typo=rng.choice([0, 0, 0, 0.004, 0.01, 0.02]), acr=rng.choice([0, 0.2, 0.5, 0.8]),
        lex=rng.choice([0, 0, 0.2, 0.5]), ms=rng.choice([0, 0, 0.2, 0.5]),
        zh=rng.random() < CHINESE_MSG_P, part=rng.choice([0, 0.15, 0.35, 0.6]),
        interj=rng.choice([0, 0, 0.1, 0.25]), fill=rng.choice([0, 0, 0.1, 0.25]),
        punct=rng.choice([0, 0, 0.15, 0.3]), lower=rng.choice([0, 0.2, 0.5, 0.8]),
        upper=rng.choice([0, 0, 0, 0.1]), cap=rng.choice([0, 0.3, 0.7]))


class Clause:
    def __init__(self, pre, loc, suf, base, fam, flags, relayed):
        self.pre, self.loc, self.suf, self.base = pre, loc, suf, base
        self.fam, self.flags, self.relayed = fam, flags, relayed
        self.text = pre + (loc or "") + suf


def render_clause(fam, ctx, rng, pool, want_loc=False, is_event=False, avoid=()):
    cands = fam.with_loc if want_loc and fam.with_loc else fam.variants
    v = rng.choice(cands)
    v = v.replace("{n}", str(rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8]))).replace("{t}", rng.choice(TIMES)) \
         .replace("{m}", str(rng.choice([5, 10, 15, 20, 30])))
    flags = set()
    if ACRO_RE.search(v):
        flags.add("acronym")
    if NATIVE_TYPO_RE.search(v):
        flags.add("typo")
    relayed = bool(is_event and RELAY_RE.search(v))
    if "{L}" in v:
        pre, suf = v.split("{L}")
        for _ in range(20):
            loc, base = pool.gen(rng)
            if loc not in avoid:
                break
        loc = typo_text(loc, ctx["typo"] * 0.8, rng, flags)
    else:
        pre, suf, loc, base = v, "", None, None
        pre, suf = "", pre  # no-location variant: everything is "suffix"
    pre, suf = noise_piece(pre, ctx, rng, flags), noise_piece(suf, ctx, rng, flags)
    if is_event and not relayed and rng.random() < 0.08:
        pre = rng.choice(RELAY_PRE) + pre
        relayed = True
    if rng.random() < ctx["fill"]:
        pre = rng.choice(FILLERS) + pre
    # particle / interjection / punctuation (before a trailing '?')
    tail = ""
    q = suf.endswith("?")
    if q:
        suf = suf[:-1]
    if rng.random() < ctx["part"]:
        tail += " " + rng.choice(PART_EVENT if is_event else PART_DECOY)
    if rng.random() < ctx["interj"]:
        pool_i = INTERJ + (["shiok"] if fam.cat in ("PICKED_UP", "DROPPED_OFF", "chitchat") else [])
        tail += " " + rng.choice(pool_i)
    suf += tail
    if q:
        suf += "?"
    elif rng.random() < ctx["punct"]:
        suf += rng.choice([".", "!", "...", "!!"])
    # casing
    r = rng.random()
    if r < ctx["upper"]:
        pre, suf = pre.upper(), suf.upper()
        loc = loc.upper() if loc else loc
    elif r < ctx["upper"] + ctx["lower"]:
        pre, suf = pre.lower(), suf.lower()
        loc = loc.lower() if loc else loc
    elif rng.random() < ctx["cap"]:
        if pre:
            pre = pre[0].upper() + pre[1:]
        elif loc:
            loc = loc[0].upper() + loc[1:]
    pre = pre.lstrip() if not pre.strip() else pre
    return Clause(pre, loc, suf, base, fam, flags, relayed)


# -------------------------------------------------------------- messages
class Gen:
    def __init__(self, split, groups, pool, seen):
        self.split, self.g, self.pool, self.seen = split, groups[split], pool, seen
        self.rng = random.Random("%d-%s" % (SEED, split))
        self.bases = set()
        self.n = 0

    def event_clause(self, ctx, label=None, want_loc=False, avoid=()):
        rng = self.rng
        if label is None and rng.random() < COMBO_P:
            fam = rng.choice(self.g["combo"])
        else:
            label = label or rng.choices(list(LABEL_W), list(LABEL_W.values()))[0]
            fam = rng.choice(self.g["events"][label])
        return render_clause(fam, ctx, rng, self.pool, want_loc, True, avoid)

    def decoy_clause(self, ctx):
        rng = self.rng
        tag = rng.choice(list(self.g["decoy"]))
        return render_clause(rng.choice(self.g["decoy"][tag]), ctx, rng, self.pool)

    def chat_clause(self, ctx):
        return render_clause(self.rng.choice(self.g["chat"]), ctx, self.rng, self.pool)

    def plan(self, ctx):
        rng = self.rng
        if rng.random() < NO_EVENT_P:
            if rng.random() < 0.62:
                return [self.decoy_clause(ctx) for _ in range(1 if rng.random() < 0.75 else 2)]
            cl = [self.chat_clause(ctx)]
            r = rng.random()
            if r < 0.2:
                cl.append(self.decoy_clause(ctx))
            elif r < 0.3:
                cl.append(self.chat_clause(ctx))
            return cl
        if rng.random() < MULTI_P:
            n = 2 if rng.random() < 0.75 else 3
            if rng.random() < 0.35:
                label = rng.choices(list(LABEL_W), list(LABEL_W.values()))[0]
                cl = []
                for _ in range(n):
                    cl.append(self.event_clause(ctx, label, True, {c.loc for c in cl if c.loc}))
            else:
                cl = [self.event_clause(ctx) for _ in range(n)]
            extra = 0.18
        else:
            cl = [self.event_clause(ctx)]
            extra = 0.12
        if rng.random() < extra:
            d = self.decoy_clause(ctx)
            if rng.random() < 0.8:
                cl.append(d)
            else:
                cl.insert(0, d)
        elif rng.random() < 0.06:
            cl.append(self.chat_clause(ctx))
        return cl

    def message(self):
        rng = self.rng
        ctx = sample_ctx(rng)
        clauses = self.plan(ctx)
        text, events, spans, ids, bases = "", [], [], [], set()
        flags, relayed, decoy_tags = set(), False, set()
        for i, c in enumerate(clauses):
            if i:
                text += rng.choices([x for x, _ in CONNECTORS], [w for _, w in CONNECTORS])[0]
            s = len(text)
            text += c.text
            e = len(text)
            assert text[s:e] == c.text
            ids.append(c.fam.tid)
            flags |= c.flags
            if c.base:
                bases.add(c.base)
            if c.fam.labels:
                loc = None
                if c.loc is not None:
                    ls = s + len(c.pre)
                    loc = [ls, ls + len(c.loc)]
                    assert text[ls:ls + len(c.loc)] == c.loc
                for lab in c.fam.labels:
                    events.append({"label": lab, "location": loc})
                    spans.append([s, e])
                relayed |= c.relayed
            else:
                decoy_tags.add(c.fam.tag)
        if text in self.seen:
            return None
        ph = set(decoy_tags)
        ph |= {f for f in flags if f in ("acronym", "typo")}
        if MALAY_RE.search(text):
            ph.add("malay_hokkien")
        if CJK_RE.search(text):
            ph.add("chinese")
        labs = [e["label"] for e in events]
        if len(events) >= 2:
            ph.add("multi_event")
        if any(v > 1 for v in Counter(labs).values()) and len({tuple(sp) for sp in spans}) > 1:
            ph.add("repeated_label")
        if events and decoy_tags:
            ph.add("mixed_realis")
        if relayed:
            ph.add("relayed_report")
        if any(e["location"] is None for e in events):
            ph.add("no_location")
        self.seen.add(text)
        self.bases |= bases
        self.n += 1
        primary = next((c.fam.tid for c in clauses if c.fam.labels), ids[0])
        return {"id": "prog-%s-%05d" % (self.split, self.n), "text": text, "events": events,
                "meta": {"split": self.split, "source": "programmatic", "template_id": primary,
                         "template_ids": ids,
                         "phenomena": [p for p in records.PHENOMENA if p in ph],
                         "event_clauses": spans}}

    def run(self, n):
        rows = []
        while len(rows) < n:
            for _ in range(5000):
                r = self.message()
                if r:
                    rows.append(r)
                    break
            else:
                raise RuntimeError("could not generate a unique message")
        return rows


# ------------------------------------------------------------------ main
def main():
    groups = build_families()
    pools = locations.build_pools()
    for s in SIZES:  # coverage assertions
        assert all(groups[s]["events"][l] for l in T.EVENT_CATS) and groups[s]["combo"] and groups[s]["chat"]
        assert all(groups[s]["decoy"][t] for t in T.DECOY_CATS)
    seen, data, bases = set(), {}, {}
    for s in ("train", "dev", "test"):
        g = Gen(s, groups, pools[s], seen)
        data[s] = g.run(SIZES[s])
        bases[s] = g.bases
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    paths = []
    for s, rows in data.items():
        p = os.path.join(ROOT, "data", OUT[s])
        records.write_jsonl(p, rows)
        paths.append(p)

    print("== family counts (train/dev/test) ==")
    for label in T.EVENT_CATS:
        print(" %-22s %s" % (label, "/".join(str(len(groups[s]["events"][label])) for s in SIZES)))
    for tag in T.DECOY_CATS:
        print(" %-22s %s" % (tag, "/".join(str(len(groups[s]["decoy"][tag])) for s in SIZES)))
    print(" %-22s %s" % ("chitchat", "/".join(str(len(groups[s]["chat"])) for s in SIZES)))
    print(" %-22s %s" % ("combo", "/".join(str(len(groups[s]["combo"])) for s in SIZES)))
    print("street/estate names total:", locations.street_count())

    print("\n== validator ==")
    rc = subprocess.call([sys.executable, os.path.join(HERE, "records.py"), "validate"] + paths)
    print("validator exit code:", rc)

    print("\n== leakage checks ==")
    tids = {s: {t for r in rows for t in r["meta"]["template_ids"]} for s, rows in data.items()}
    ptids = {s: {r["meta"]["template_id"] for r in rows} for s, rows in data.items()}
    for a, b in (("test", "train"), ("dev", "train"), ("test", "dev")):
        print(" template_id overlap %s&%s: %d" % (a, b, len(tids[a] & tids[b] | ptids[a] & ptids[b])))
        print(" location-base overlap %s&%s: %d" % (a, b, len(bases[a] & bases[b])))
    texts = [r["text"] for rows in data.values() for r in rows]
    print(" duplicate texts across all splits:", len(texts) - len(set(texts)))
    for s, rows in data.items():
        for r in rows:
            assert r["meta"]["split"] == s and r["meta"]["source"] == "programmatic"
            assert set(r["meta"]["phenomena"]) <= set(records.PHENOMENA)

    print("\n== distributions ==")
    for s, rows in data.items():
        lab = Counter(e["label"] for r in rows for e in r["events"])
        ph = Counter(p for r in rows for p in r["meta"]["phenomena"])
        ne = sum(1 for r in rows if not r["events"])
        ev = [r for r in rows if r["events"]]
        multi = sum(1 for r in ev if len(r["events"]) > 1)
        tot = sum(lab.values())
        print("[%s] n=%d no-event=%.1f%% multi-of-event-msgs=%.1f%% chinese-msgs=%.1f%% events=%d"
              % (s, len(rows), 100 * ne / len(rows), 100 * multi / len(ev),
                 100 * ph["chinese"] / len(rows), tot))
        print("   labels:", {k: "%d (%.0f%%)" % (v, 100 * v / tot) for k, v in sorted(lab.items())})
        print("   phenomena:", dict(sorted(ph.items())))
        print("   no-location events: %d" % sum(1 for r in rows for e in r["events"] if e["location"] is None))

    print("\n== 15 random test examples ==")
    rr = random.Random(7)
    for r in rr.sample(data["test"], 15):
        evs = [(e["label"], r["text"][e["location"][0]:e["location"][1]] if e["location"] else None)
               for e in r["events"]]
        print(repr(r["text"]), "->", evs, r["meta"]["template_ids"], r["meta"]["phenomena"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
