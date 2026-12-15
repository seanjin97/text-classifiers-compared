import unittest

import numpy as np

from comparators.qwen.evaluate import align, labels, metrics, paired


class EvaluationTests(unittest.TestCase):
    def test_repeated_label(self):
        event = {"label": "DROPPED_OFF", "location": [2, 3]}
        self.assertEqual(labels({"events": [event, event]}),
                         labels({"events": [dict(event, location=None)]}))

    def test_invalid_never_matches_none(self):
        self.assertNotEqual(labels({"events": []}), labels({"events": [], "valid": False}))

    def test_ids(self):
        a = {"id": "a", "events": []}
        b = {"id": "b", "events": [{"label": "PICKED_UP"}]}
        np.testing.assert_array_equal(align([a, b], ["b", "a"]), [labels(b), labels(a)])
        for rows in [[a], [a, b, a], [a, dict(b, id="c")]]:
            with self.assertRaises(ValueError):
                align(rows, ["a", "b"])

    def test_metrics(self):
        y = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=bool)
        p = y.copy()
        p[1, 1] = False
        out = metrics(y, p)
        self.assertEqual(out["exact"], .5)
        self.assertEqual(out["multi_exact"], 0)
        self.assertAlmostEqual(out["micro_f1"], 2/3)
        rows = [{"meta": {"source": "llm_hard", "template_id": "same"}}]*2
        self.assertEqual(paired(rows, y, y, p)["ci95"], [50, 50])
