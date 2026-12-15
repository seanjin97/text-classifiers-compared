import json
import math

from src.eval import score as S
from src.eval.compare import compare

T = "DO at blk 123 jurong west"          # span [6,25] = 'blk 123 jurong west'


def rec(i, text, events, phen=(), source="programmatic", tpl=None):
    return {"id": i, "text": text, "events": [{"label": l, "location": loc} for l, loc in events],
            "meta": {"source": source, "template_id": tpl or i, "phenomena": list(phen)}}


def pr(i, events, valid=True):
    return {"id": i, "events": [{"label": l, "location": loc} for l, loc in events], "valid": valid}


def one(gold_events, pred_events, text=T, valid=True):
    g = rec("a", text, gold_events)
    return S.message_stats(g, pr("a", pred_events, valid))


def test_duplicates_counted():
    g = [("DROPPED_OFF", [0, 2]), ("DROPPED_OFF", [0, 2])]
    s = one(g, [("DROPPED_OFF", [0, 2])])
    assert not s["exact"] and s["strict_tp"] == 1 and s["gold_n"] == 2 and s["pred_n"] == 1
    assert one(g, g)["exact"]
    assert one(g, g + [("DROPPED_OFF", [0, 2])])["exact"] is False


def test_order_independent():
    g = [("PICKED_UP", [0, 2]), ("DROPPED_OFF", None)]
    assert one(g, g[::-1])["exact"]


def test_null_span_not_equal_to_span():
    s = one([("PICKED_UP", None)], [("PICKED_UP", [0, 2])])
    assert not s["exact"] and s["strict_tp"] == 0 and s["lenient_tp"] == 0 and s["label_tp"]["PICKED_UP"] == 1
    s = one([("PICKED_UP", None)], [("PICKED_UP", None)])
    assert s["exact"] and s["lenient_tp"] == 1


def test_invalid_is_wrong_not_empty():
    s = one([("DROPPED_OFF", [0, 2])], [("DROPPED_OFF", [0, 2])], valid=False)
    assert not s["valid"] and not s["exact"] and s["strict_tp"] == 0 and s["pred_n"] == 0
    # invalid on a gold-empty message is NOT an exact match (an empty prediction would be)
    assert one([], [], valid=False)["exact"] is False and one([], [])["exact"] is True
    # unknown label and out-of-range span are invalid too
    assert not one([("DROPPED_OFF", None)], [("BOGUS", None)])["valid"]
    assert not one([("DROPPED_OFF", None)], [("DROPPED_OFF", [5, 999])])["valid"]


def test_lenient_overlap_threshold():
    g = [("DROPPED_OFF", [6, 25])]
    assert one(g, [("DROPPED_OFF", [6, 13])])["lenient_tp"] == 1      # 'blk 123' F1 = 0.667
    assert one(g, [("DROPPED_OFF", [6, 13])])["strict_tp"] == 0
    assert one(g, [("DROPPED_OFF", [20, 25])])["lenient_tp"] == 0     # 'west' F1 = 0.4
    assert one(g, [("PICKED_UP", [6, 25])])["lenient_tp"] == 0        # label must match


def test_lenient_one_to_one():
    text = "DO blk 1 st DO blk 1 st"
    g = [("DROPPED_OFF", [3, 11]), ("DROPPED_OFF", [15, 23])]
    s = one(g, [("DROPPED_OFF", [3, 11]), ("DROPPED_OFF", [3, 11])], text=text)
    assert s["lenient_tp"] == 2  # texts identical, each pred matches a distinct gold
    s = one([g[0]], [("DROPPED_OFF", [3, 11]), ("DROPPED_OFF", [3, 11])], text=text)
    assert s["lenient_tp"] == 1


def test_aggregate_hand_computed(tmp_path):
    gold = [
        rec("m1", "PO Bedok", [("PICKED_UP", [3, 8])], ["acronym"]),
        rec("m2", "DO blk 5, RTS hub", [("DROPPED_OFF", [3, 8]), ("RETURNED_CANCELLED", [13, 16])], ["multi_event"]),
        rec("m3", "pls PO", [], ["request_decoy"]),
        rec("m4", "ok noted", [], ["chitchat"]),
        rec("m5", "shop close", [("NOT_PICKED_UP_NO_SHOW", None)], [], source="llm_natural"),
    ]
    preds = {
        "m1": pr("m1", [("PICKED_UP", [3, 8])]),                                   # exact
        "m2": pr("m2", [("DROPPED_OFF", [3, 8]), ("RETURNED_CANCELLED", None)]),   # 1 of 2 strict
        "m3": pr("m3", [("PICKED_UP", None)]),                                     # false event
        "m4": pr("m4", []),                                                        # correct empty
        # m5 missing -> invalid
    }
    r = S.evaluate(gold, preds, n_boot=50)
    assert math.isclose(r["exact_match"], 2 / 5)               # m1 and m4
    assert math.isclose(r["exact_match_event_bearing"], 1 / 3)  # m1 of m1,m2,m5
    st = r["event_strict"]                                       # gold 4 events, pred 4, tp 2
    assert (st["tp"], st["fp"], st["fn"]) == (2, 2, 2) and math.isclose(st["f1"], 0.5)
    lo = r["event_label_only"]                                   # tp 3 (PU, DO, RTS), fp 1 (m3 PU)
    assert (lo["tp"], lo["fp"], lo["fn"]) == (3, 1, 1)
    assert math.isclose(r["false_event_rate"], 1 / 2)
    assert math.isclose(r["false_event_rate_by_decoy"]["request_decoy"]["false_event_rate"], 1.0)
    assert math.isclose(r["false_event_rate_by_decoy"]["chitchat"]["false_event_rate"], 0.0)
    assert math.isclose(r["invalid_rate"], 1 / 5) and r["n_missing_predictions"] == 1
    assert r["no_show_recall"] == 0.0
    assert r["per_label_strict"]["PICKED_UP"]["support"] == 1
    assert r["per_label_strict"]["PICKED_UP"]["fp"] == 1          # m3
    # location spans: gold 3 non-null ([3,8],[3,8],[13,16]) ; pred non-null 2 ([3,8],[3,8]) -> tp 2
    ls = r["location_span"]
    assert (ls["tp"], ls["fp"], ls["fn"]) == (2, 0, 1)
    assert r["slices"]["source:llm_natural"]["exact_match"] == 0.0
    assert r["slices"]["phenomenon:acronym"]["exact_match"] == 1.0
    assert r["slices"]["phenomenon:multi_event"]["strict_f1"] == 0.5
    ci = r["bootstrap"]["ci95"]["exact_match"]
    assert 0 <= ci["lo"] <= ci["hi"] <= 1


def test_cli_and_compare(tmp_path):
    gold = [rec(f"g{i}", "DO blk 5", [("DROPPED_OFF", [3, 8])], tpl=f"t{i % 3}") for i in range(12)]
    gp = tmp_path / "gold.jsonl"
    gp.write_text("\n".join(json.dumps(g) for g in gold))
    good = tmp_path / "good.jsonl"
    good.write_text("\n".join(json.dumps(pr(g["id"], [("DROPPED_OFF", [3, 8])])) for g in gold))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(pr(g["id"], [])) for g in gold))
    out = tmp_path / "m.json"
    S.main(["--gold", str(gp), "--pred", str(good), "--out", str(out), "--n-boot", "100"])
    m = json.load(open(out))
    assert m["exact_match"] == 1.0 and m["bootstrap"]["n_clusters"] == 3
    c = compare(gold, S.load_pred(str(good)), S.load_pred(str(bad)), n_boot=100)
    assert c["exact_match"]["diff"] == 1.0 and c["strict_f1"]["ci95"][0] > 0
