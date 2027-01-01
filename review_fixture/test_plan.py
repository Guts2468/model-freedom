import unittest
from .items import Item
from .report import plan_report

class PlanTests(unittest.TestCase):
    def test_skip_oversized_then_exact_fit(self):
        items = [Item("large", 11), Item("small", 4), Item("medium", 6)]
        self.assertEqual(plan_report(items, 10), {"names": ["small", "medium"], "unused_bytes": 0})

    def test_empty(self):
        self.assertEqual(plan_report([], 10), {"names": [], "unused_bytes": 10})

    def test_negative_capacity(self):
        with self.assertRaises(ValueError):
            plan_report([], -1)

    def test_respects_remaining_capacity_and_continues_after_skipping(self):
        items = [Item("first", 7), Item("skip", 5), Item("last", 3)]
        self.assertEqual(plan_report(items, 10), {"names": ["first", "last"], "unused_bytes": 0})
