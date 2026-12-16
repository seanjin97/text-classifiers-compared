import json
import unittest
from unittest.mock import patch

from src.eval.pairs import compare, outcome
from src.bench.guide_check import examples
from src.classical.nearest import Nearest, check, transfer
from src.llm.sonnet import blind, classify, resolve


class Checks(unittest.TestCase):
    def setUp(self):
        self.row = examples()[0]
        self.text = self.row["text"]

    def test_transfer(self):
        text = self.text.replace("AMK hub", "新加坡")
        events = next(Nearest([self.row]).predict([text]))
        self.assertEqual(text[slice(*events[0]["location"])], "新加坡")
        self.assertIsNone(transfer(self.row, "different")[0]["location"])

    def test_deterministic(self):
        m = Nearest([self.row, dict(self.row, events=[])])
        self.assertEqual(list(m.predict([self.text, "🍀"])), [self.row["events"], []])

    def test_leakage(self):
        with self.assertRaises(ValueError):
            check([self.row], [self.row])
        with self.assertRaises(ValueError):
            check([dict(self.row, meta={"split": "test"})], [])

    def test_quote(self):
        event = {"label": "PICKED_UP", "location": "AMK hub"}
        data = [{"id": 0, "events": [event]}]
        self.assertEqual(next(resolve([self.row], json.dumps(data)))["events"], self.row["events"])
        for raw in ["bad", "[]", json.dumps(data*2), json.dumps(data).replace("AMK hub", "Mars")]:
            self.assertFalse(next(resolve([self.row], raw))["valid"])

    def test_duplicates(self):
        repeated = dict(self.row, events=self.row["events"]*2)
        self.assertEqual(outcome(repeated, self.row), "label_error")
        self.assertEqual(outcome(self.row, {"events": transfer(self.row, "x")}), "location_only_error")

    def test_missing(self):
        row = dict(self.row, events=[])
        self.assertEqual(outcome(row, dict(row, valid=False)), "invalid")
        scores = compare([row], {}, {0: row})["all"]
        self.assertEqual((scores["a_invalid"], scores["b_only"]), (1, 1))

    def test_guide(self):
        rows = examples()
        self.assertEqual((len(rows), sum(bool(r["events"]) for r in rows)), (33, 16))

    @patch("builtins.print")
    @patch("src.llm.sonnet.subprocess.run")
    def test_blind(self, call, mock_print):
        model = "claude-sonnet-5-5"
        call.return_value.stdout = json.dumps({"modelUsage": {model: {}}, "result": "[]"})
        classify([dict(self.row, meta={"secret": 1})], model)
        self.assertEqual(json.loads(call.call_args.kwargs["input"]), blind([self.row]))
        self.assertEqual(set(blind([self.row])[0]), {"id", "text"})
        with self.assertRaises(ValueError):
            classify([self.row], "sonnet")
        call.return_value.stdout = '{"modelUsage":{"other":{}}}'
        with self.assertRaises(RuntimeError):
            classify([self.row], model)
