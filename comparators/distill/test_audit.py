import unittest

from comparators.distill.audit import overlaps, verify_inputs


class SplitChecks(unittest.TestCase):
    def test_blind(self):
        row = {"id": "a", "text": "PO done"}
        verify_inputs([dict(row, events=[])], [row])
        with self.assertRaises(ValueError):
            verify_inputs([row], [dict(row, events=[])])
        with self.assertRaises(ValueError):
            verify_inputs([row, row], [row, row])

    def test_overlap(self):
        hits = []
        base = [{"text": "PO 55"}, {"text": "abcdefghijkl"}]
        rows = [{"id": "a", "text": " po   72 "},
                {"id": "b", "text": "abcdefghijklm"},
                {"id": "c", "text": "another text"}]
        self.assertEqual(overlaps(base, rows, hits), {"exact": 1, "near_only": 1})
        self.assertEqual(hits, ["a", "b"])
