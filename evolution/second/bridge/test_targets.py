"""Unit contracts for the third ABI. No engine or model files required."""

import unittest

import numpy as np

from .engine import dtype, legacy_dtype, validate_targets


class TargetTests(unittest.TestCase):
    def setUp(self):
        s = np.zeros(3, dtype=dtype(256))
        s["entity"] = -1
        s["entity"][:, :2] = (1, 3)
        s["mask"] = 7
        s["target_mask"][:, 1:3] = (3, 2)
        s["a"] = [1, 2, 0]
        s["cast"] = [0, 1, -1]
        s["label"] = [1, -1, 1]
        s["label_cast"] = [1, -1, 0]
        self.s = s

    def test_predecessor_is_an_exact_prefix(self):
        for w in (256, 512):
            earlier = legacy_dtype(w)
            current = dtype(w)
            self.assertEqual(earlier.itemsize, current.fields["m"][1])
            for name in earlier.names:
                self.assertEqual(current.fields[name], earlier.fields[name])

    def test_expert_action_and_destination_are_independent_of_policy(self):
        validate_targets(self.s)
        with self.assertRaises(ValueError):
            validate_targets(self.s, teacher=True)
        self.s["label"] = self.s["a"]
        self.s["label_cast"] = self.s["cast"]
        validate_targets(self.s, teacher=True)

    def test_reject_impossible_destinations(self):
        edits = (
            ("cast", 0, 8),
            ("cast", 1, 0),
            ("cast", 2, 0),
            ("label_cast", 0, -1),
            ("label_cast", 1, 1),
            ("label_cast", 2, 2),
            ("current", 0, 2),
            ("entity", (0, 1), 1),
            ("entity", (0, 0), -1),
            ("target_mask", (0, 0), 1),
            ("target_mask", (0, 1), 7),
            ("target_mask", (0, 63), 1),
            ("target_scores", (0, 1), np.inf),
            ("m", (1, 1), np.nan),
        )
        for field, index, value in edits:
            with self.subTest(field=field, index=index):
                bad = self.s.copy()
                bad[field][index] = value
                with self.assertRaises(ValueError):
                    validate_targets(bad)


if __name__ == "__main__":
    unittest.main()
