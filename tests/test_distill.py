import json
import random

import numpy as np
import pytest

from src.distill import build_transfer as bt
from src.distill import cascade, mt5_student as m5, teacher
from src.llm.resolve import resolve_events


# ------------------------------------------------------------------ build_transfer
def test_town_filter_terms_and_boundaries():
    terms = bt.test_town_terms()
    for t in ("Sengkang", "SK", "SK hub", "Changi City Point", "Jewel", "Paya Lebar", "PLQ", "Ubi Techpark",
              "Fernvale Rd", "Dover Cres", "Rivervale Crest"):
        assert t in terms
    rx = bt.town_regex()
    assert rx.search("po done at SENGKANG east way")
    assert rx.search("drop at jewel #01-02")
    assert rx.search("blk 5 fernvale   rd")          # whitespace-tolerant
    assert not rx.search("sk8ter parcel")             # word boundary
    assert not rx.search("tampines mall done")
    assert not rx.search("Jewelry shop closed")


def test_normalise():
    assert bt.normalise("  PO  done\tblk 123 ") == "po done blk ###"


def test_near_dup_index_matches_brute_force():
    rng = random.Random(1)
    words = "po do rts blk st ave mall mrt hub done liao pls cannot find parcel tampines bedok yishun".split()
    ref = [" ".join(rng.choices(words, k=rng.randint(3, 9))) for _ in range(150)]
    idx = bt.NearDupIndex(ref)
    probes = [r + " lah" for r in ref[:20]] + [" ".join(rng.choices(words, k=6)) for _ in range(150)]
    for q in probes:
        brute = max(bt.jaccard(bt.shingles(q), bt.shingles(r)) for r in ref)
        assert idx.is_near_dup(q) == (brute >= 0.8)


def _draft(i, text, label="PICKED_UP", loc="blk 1 bedok st 1"):
    ev = [{"label": label, "location_text": loc, "clause_text": text}] if loc else []
    return {"id": f"x-{i}", "text": text, "events": ev,
            "meta": {"split": "transfer", "source": "llm_transfer", "template_id": f"x-{i}", "phenomena": []}}


def test_build_pipeline(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({"id": "t", "text": "PO done at blk 77 yishun ave 5 just now thanks"}) + "\n")
    drafts = [_draft(0, "PO done blk 12 bedok st 1", loc="blk 12 bedok st 1"),
              _draft(1, "po done blk 99 bedok st 1", loc="blk 99 bedok st 1"),      # normalised duplicate of 0
              _draft(2, "PO done at blk 8 sengkang east way", loc="blk 8 sengkang east way"),  # test town
              _draft(3, "PO done at blk 77 yishun ave 5 just now thanks!", loc="blk 77 yishun ave 5"),  # near-dup of test
              _draft(4, "nothing to report", loc=None),
              {"id": "bad", "text": "x", "events": [{"label": "NOPE", "location_text": None, "clause_text": "x"}],
               "meta": {"split": "transfer", "source": "s", "template_id": "b", "phenomena": []}}]
    for k in range(40):
        drafts.append(_draft(100 + k, f"DO liao blk {k}{k}{k} tampines ave {k+3} wk{chr(97+k%26)*3}", label="DROPPED_OFF",
                             loc=f"blk {k}{k}{k} tampines ave {k+3}"))
    (raw / "xfer_0.draft.jsonl").write_text("\n".join(json.dumps(d) for d in drafts) + "\n")
    st = bt.build(str(raw / "xfer_*.draft.jsonl"), test_files=[str(test)], out_dir=str(tmp_path / "out"),
                  stats_path=str(tmp_path / "stats.json"), batch_size=10)
    t = st["per_shard"]["xfer_0"]
    assert t["drop_test_town"] == 1 and t["drop_exact_duplicate"] >= 1 and t["drop_near_dup_of_test"] == 1
    assert t["invalid_or_unconvertible"] == 1
    tr = [json.loads(l) for l in open(tmp_path / "out/transfer_train.jsonl")]
    dv = [json.loads(l) for l in open(tmp_path / "out/transfer_dev.jsonl")]
    assert len(tr) + len(dv) == t["kept"] and len(dv) == round(0.1 * t["kept"])
    assert {r["meta"]["split"] for r in tr} == {"transfer_train"} and {r["meta"]["split"] for r in dv} == {"transfer_dev"}
    b0 = [json.loads(l) for l in open(tmp_path / "out/teacher_inputs/batch_00.jsonl")]
    assert len(b0) == 10 and set(b0[0]) == {"id", "text"}


# ------------------------------------------------------------------ teacher
def test_align_clauses():
    text = "PO done blk 5 bedok st 1, then DO done at tampines mall"
    ev = [{"label": "PICKED_UP", "location": [text.index("blk 5"), text.index("blk 5") + 15]},
          {"label": "DROPPED_OFF", "location": [text.index("tampines"), len(text)]}]
    cl = teacher.align_clauses(text, ev)
    assert cl[0][1] <= cl[1][0]
    assert text[cl[1][0]:cl[1][1]].startswith("DO done")


def test_align_null_cue_and_whole_span():
    text = "tak jumpa the parcel, rts liao"
    ev = [{"label": "RETURNED_CANCELLED", "location": None}, {"label": "MISSING_NOT_FOUND", "location": None}]
    cl = teacher.align_clauses(text, ev)
    assert text[cl[0][0]:cl[0][1]] == "rts liao" and text[cl[1][0]:cl[1][1]] == "tak jumpa the parcel"
    three = ev + [{"label": "PICKED_UP", "location": None}]
    assert teacher.align_clauses(text, three)[2] == [0, len(text)]


def test_resolve_events_cursor_and_invalid():
    t = "po at blk 1 st and do at blk 1 st"
    r = resolve_events(t, {"events": [{"label": "PICKED_UP", "location_text": "blk 1 st"},
                                      {"label": "DROPPED_OFF", "location_text": "blk 1 st"}]})
    assert r["valid"] and r["events"][0]["location"] == [6, 14] and r["events"][1]["location"] == [6, 14]  # same quote re-finds the first occurrence (existing behaviour)
    assert not resolve_events(t, {"events": [{"label": "X", "location_text": None}]})["valid"]
    assert not resolve_events(t, {"events": [{"label": "PICKED_UP", "location_text": "nowhere"}]})["valid"]
    assert not resolve_events(t, None)["valid"]


# ------------------------------------------------------------------ mt5 student
def test_target_roundtrip():
    text = "PO blk 5 bedok st 1 and DO liao"
    rec = {"text": text, "events": [{"label": "PICKED_UP", "location": [3, 19]},
                                    {"label": "DROPPED_OFF", "location": None}]}
    s = m5.target_string(rec)
    assert s == "PICKED_UP @ blk 5 bedok st 1 ; DROPPED_OFF @ -"
    ev, valid = m5.decode_events(text, s)
    assert valid and ev == rec["events"]
    assert m5.target_string({"text": "hi", "events": []}) == "NONE"
    assert m5.decode_events("hi", "NONE") == ([], True)


@pytest.mark.parametrize("bad", ["", "garbage", "PICKED_UP", "FOO @ x", "PICKED_UP @ missing quote", "PICKED_UP @ -  ;  "])
def test_unparseable_is_invalid(bad):
    ev, valid = m5.decode_events("po at blk 1", bad)
    assert not valid and ev == []


def test_idmap_and_prune_tiny_model():
    from transformers import MT5Config, MT5ForConditionalGeneration
    import torch
    cfg = MT5Config(vocab_size=100, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2,
                    tie_word_embeddings=False, decoder_start_token_id=0)
    model = MT5ForConditionalGeneration(cfg)
    keep = [0, 1, 2, 10, 50, 99]
    im = m5.IdMap(keep, 100)
    assert im.enc([50, 7, 99]) == [4, 2, 5] and im.dec([4, 5]) == [50, 99]
    w = model.lm_head.weight.data[keep].clone()
    m5.prune_model(model, keep)
    assert model.get_input_embeddings().weight.shape == (6, 16) and torch.equal(model.lm_head.weight.data, w)
    out = model(input_ids=torch.tensor([[3, 4, 1]]), labels=torch.tensor([[3, 1]]))
    assert out.logits.shape[-1] == 6


def test_make_batches_cover_all_and_bucketed():
    ex = [([1] * n, [1] * 3) for n in rng_lengths()]
    b = m5.make_batches(ex, 16, random.Random(0), chunk_mult=4)
    assert sorted(i for x in b for i in x) == list(range(len(ex)))


def rng_lengths():
    r = random.Random(0)
    return [r.randint(3, 60) for _ in range(200)]


# ------------------------------------------------------------------ cascade
def _gold(i, label="PICKED_UP"):
    return {"id": f"g{i}", "text": "po at blk 1 st", "events": [{"label": label, "location": [6, 14]}],
            "meta": {"source": "llm_natural", "phenomena": []}}


def test_cascade_routes_lowest_confidence_and_invalid(tmp_path):
    gold = [_gold(i) for i in range(10)]
    wrong = {"label": "DROPPED_OFF", "location": [6, 14]}
    right = {"label": "PICKED_UP", "location": [6, 14]}
    student, sonnet = {}, {}
    for i in range(10):
        bad = i < 4  # the 4 lowest-confidence students are wrong
        student[f"g{i}"] = {"id": f"g{i}", "events": [wrong if bad else right], "valid": True, "confidence": -5.0 + i}
        sonnet[f"g{i}"] = {"id": f"g{i}", "events": [right], "valid": True}
    student["g9"]["valid"] = False  # invalid is always routed (even though its confidence is highest)
    wj = lambda p, d: open(p, "w").write("\n".join(json.dumps(x) for x in d) + "\n")
    wj(tmp_path / "g.jsonl", gold); wj(tmp_path / "s.jsonl", list(student.values()))
    wj(tmp_path / "n.jsonl", list(sonnet.values())); wj(tmp_path / "d.jsonl", gold); wj(tmp_path / "ds.jsonl", list(student.values()))
    res = cascade.run("t", [str(tmp_path / "g.jsonl")], str(tmp_path / "s.jsonl"), str(tmp_path / "n.jsonl"),
                      [str(tmp_path / "d.jsonl")], str(tmp_path / "ds.jsonl"), out_dir=str(tmp_path / "o"))
    curve = {r["route_rate_target"]: r for r in res["curve"]}
    assert curve[0.0]["exact_match"] == pytest.approx(0.6) and curve[0.0]["sonnet_call_share"] == pytest.approx(0.1)
    assert curve[0.4]["exact_match"] == pytest.approx(0.9)       # invalid + 3 lowest routed, one wrong remains
    assert curve[0.5]["exact_match"] == pytest.approx(1.0)
    assert curve[1.0]["exact_match"] == 1.0
    ex = [curve[r]["exact_match"] for r in sorted(curve)]
    assert ex == sorted(ex)
    assert res["operating_point"]["test_realised_route_rate"] == pytest.approx(0.2)
    rows = [json.loads(l) for l in open(tmp_path / "o/confidence_t.jsonl")]
    assert {r["split"] for r in rows} == {"dev", "test"} and sum(r["routed"] for r in rows if r["split"] == "test") == 2


# ------------------------------------------------------------------ tfidf confidence
def test_tfidf_confidence_does_not_change_events(tmp_path):
    from src.classical import tfidf_crf
    tfidf_crf.train(["data/dev.jsonl"], ["data/dev.jsonl"], str(tmp_path))
    pr = tfidf_crf.Predictor(str(tmp_path))
    texts = ["PO done blk 5 bedok st 1, DO at tampines mall", "hello there", ""]
    ev, conf = pr.predict_batch_conf(texts)
    assert ev == pr.predict_batch(texts)
    assert len(conf) == 3 and all(0.0 <= c <= 1.0 for c in conf)
