"""Small counterexamples for the audit rules, without any game data."""

import unittest

import numpy as np

from ..bridge.engine import dtype
from .columns import describe
from .tests import check_history, horizons, support


class Contract(unittest.TestCase):
    def test_boundaries_and_aliases(self):
        x = np.array([[0, 1, 1, 7, 0], [0, 1, 1, 7, 0], [1, 2, 2, 7, 0], [1, 3, 3, 7, 0]], "f4")
        s = describe(list("abcde"), x, ids=np.array([0, 0, 1, 1]))
        self.assertEqual(
            [r["kind"] for r in s["columns"]], ["between", "dynamic", "dynamic", "constant", "zero"]
        )
        self.assertEqual(s["columns"][2]["same_as"], "b")
        self.assertEqual(s["summary"]["transitions"], 2)
        self.assertEqual(s["columns"][1]["jump"]["changed"], 1)
        self.assertEqual(s["summary"]["jump_fraction_gt_half_span"], 0.0)

    def test_no_present_label_in_history(self):
        trace = np.zeros(4, dtype=dtype(3))
        trace["mask"] = [1, 3, 1, 3]
        trace["a"] = trace["label"] = [0, 1, 0, 1]
        trace["hist"][2:, 0, 0] = 1
        trace["hist"][2:, 0, 7] = 1
        self.assertEqual(check_history(trace), 2)
        trace["hist"][1, 0, 7] = 1
        with self.assertRaises(ValueError):
            check_history(trace)

    def test_horizon_leak_and_mask_mismatch(self):
        names = [
            "elapsed",
            "fight_remains",
            "fixed_duration",
            "target_1_health_known",
            "target_1_health_pct",
            "leak",
        ]
        x = np.array([[0, 150, 0, 1, 100, 90], [45, 45, 0, 1, 50, 45]], "f4")
        z = np.zeros((2, 256), "f4")
        z[:, 0] = x[:, 0]
        record = horizons(names, x, z, np.array([90, 90]))
        self.assertFalse(record["failed"])
        self.assertEqual(record["exact_remaining_columns"], ["x.5"])
        x[0, 4] = 99
        self.assertIn("unbucketed_health", horizons(names, x, z, np.array([90, 90]))["failed"])
        with self.assertRaises(ValueError):
            support(
                {"features": ["legal_cast"], "actions": ["wait", "cast"]},
                np.zeros((2, 1)),
                z,
                np.array([1, 3]),
            )


if __name__ == "__main__":
    unittest.main()
