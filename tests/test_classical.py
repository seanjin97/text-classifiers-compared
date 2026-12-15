import json
import os

from src.classical import rules, tfidf_crf
from src.classical.text import find_locations, split_clauses
from src.eval import score as S

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "fixture.jsonl")


def fixture():
    return [json.loads(l) for l in open(FIX) if l.strip()]


def test_fixture_covers_labels_and_valid():
    from datagen.records import validate_record, LABELS
    rows = fixture()
    assert 35 <= len(rows) <= 50
    assert all(not validate_record(r) for r in rows)
    assert {e["label"] for r in rows for e in r["events"]} == set(LABELS)
    assert any(not r["events"] for r in rows) and any(len(r["events"]) > 1 for r in rows)
    assert any(e["location"] is None for r in rows for e in r["events"])


def test_splitter_and_locations():
    t = "PO 3pcs at Woodlands MRT then DO at #05-12 blk 7 Yishun Ring Rd"
    assert [t[s:e] for s, e in split_clauses(t)] == ["PO 3pcs at Woodlands MRT", "DO at #05-12 blk 7 Yishun Ring Rd"]
    assert [t[s:e] for s, e in find_locations(t)] == ["Woodlands MRT", "#05-12 blk 7 Yishun Ring Rd"]
    t = "delivred to guardhouse S123456, Singapore 560123"
    assert [t[s:e] for s, e in find_locations(t)] == ["S123456", "Singapore 560123"]


def test_rules_smoke_and_realis():
    assert rules.predict_events("pls PO at Bedok") == []
    assert rules.predict_events("will DO later") == []
    assert rules.predict_events("DO already?") == []
    assert rules.predict_events("DO fail cust not home") == []
    assert rules.predict_events("PO done, will DO tmr") == [{"label": "PICKED_UP", "location": None}]
    rows = fixture()
    preds = {r["id"]: {"id": r["id"], "events": rules.predict_events(r["text"]), "valid": True} for r in rows}
    res = S.evaluate(rows, preds, n_boot=20)
    assert res["exact_match"] > 0.8 and res["false_event_rate"] == 0.0


def test_tfidf_crf_smoke(tmp_path):
    md = str(tmp_path / "m")
    log = tfidf_crf.train([FIX], [FIX], md)
    assert log["training_seconds"] > 0 and os.path.exists(os.path.join(md, "crf.crfsuite"))
    out = str(tmp_path / "p.jsonl")
    tfidf_crf.main(["predict", "--test", FIX, "--model-dir", md, "--out", out])
    preds = S.load_pred(out)
    rows = fixture()
    assert len(preds) == len(rows) and all(p["valid"] for p in preds.values())
    for r in rows:  # predicted spans must be in range
        assert S.parse_pred(preds[r["id"]], r["text"]) is not None
    res = S.evaluate(rows, preds, n_boot=20)
    assert res["event_label_only"]["f1"] > 0.8  # fits its own training fixture


def test_speed_smoke(tmp_path):
    from src.bench import speed
    pred = rules.Predictor()
    texts = [r["text"] for r in fixture()]
    m = speed.measure(pred, texts, warmup=5)
    assert m["latency_batch1_ms"]["p99"] >= m["latency_batch1_ms"]["p50"] > 0
    assert m["throughput_batched_msgs_per_s"] > 0
