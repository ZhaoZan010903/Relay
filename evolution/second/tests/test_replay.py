"""Replay-only checks. No model selection or holdout data involved."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..bridge.engine import Task
from ..design import digest
from ..mechanics.summary import INDEX, ROGUE, summarize
from ..review.quality import near, verify_updates
from ..simulate import replay_controls


class LockedComparisonTest(unittest.TestCase):
    def test_only_byte_identical_heads_share_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "models/k"
            folder.mkdir(parents=True)
            files = {}
            for name, content in (("v2", b"a"), ("proposal", b"b"), ("previous", b"a")):
                p = folder / (name + ".head")
                p.write_bytes(content)
                files[p.name] = digest(p)
            task = Task("core", Path("k"), 1, 90, 180_000_000_000, 4)
            added, aliases = replay_controls(root, "k", files, task)
            self.assertEqual(aliases, {"previous": "v2"})
            self.assertEqual(set(added), {"proposal"})
            self.assertEqual(added["proposal"].base, task.base)
            self.assertEqual(added["proposal"].head, folder / "proposal.head")
            (folder / "previous.head").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "comparison head changed"):
                replay_controls(root, "k", files, task)

    def test_unobserved_decisions_do_not_mean_zero_uptime(self):
        counters = np.zeros((2, 64), dtype=float)
        counters[:, INDEX["apply_poison"]] = 1
        counters[:, INDEX["deadly_hits"]] = 20
        observations = summarize(counters, ROGUE)
        self.assertIsNone(observations["rates"]["rupture_target_share"])
        self.assertEqual(observations["totals"]["apply_poison"], 2)
        self.assertEqual(observations["per_fight"]["deadly_hits"], 20)
        with self.assertRaises(ValueError):
            near(0, None)

    def test_event_denominators_and_percentage_points(self):
        def pending():
            return {"机制诊断": {("x", "all", "proc"): (
                "shots", 123, "rate", {"previous": 0.1, "proposal": 0.08, "v2": 0.1})}}

        row = ["x", "all", "proc", "shots", 123, "%", 10, 8, 10, 0, -2]
        verify_updates("机制诊断", row, {"x": {}}, pending())
        for index, value in ((5, "次"), (8, 0.1), (10, 2)):
            broken = row.copy()
            broken[index] = value
            with self.assertRaises(ValueError):
                verify_updates("机制诊断", broken, {"x": {}}, pending())
