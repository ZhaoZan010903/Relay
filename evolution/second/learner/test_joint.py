"""Conditional target supervision and on-policy probability contracts, without SimC."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import torch

from ...arena.learn import Actor
from ..bridge.engine import Result, dtype, legacy_dtype
from ..inference.frame import pack_input
from . import Episode, fit_specialists, initialize
from .batch import joint_logp, log_probs, observations, prepare
from .model import TARGETS, Residual


class JointTargets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(481)
        schema = {
            "schema_id": 1,
            "features": ["elapsed", "fight_remains", "fixed_duration"],
            "actions": ["wait", "spell_1", "spell_2", "target_8"],
        }
        self.base = Actor(schema, "cpu", (8, 8)).dump()
        self.parents = initialize({"s": schema}, {"s": self.base}, 8, "cpu", 71)
        self.model = Residual.load(self.parents["s"])
        self.cfg = np.zeros(8, dtype="f4")
        s = np.zeros(64, dtype=dtype(3))
        s["id"] = 1
        s["x"][:, 1] = 150
        s["mask"] = 15
        s["a"] = s["label"] = np.arange(len(s)) % 2 + 1
        s["target_mask"][:, 1:4] = (129, 129, 128)
        s["cast"] = s["label_cast"] = np.where(s["a"] == 1, 7, 0)
        s["current"] = 0
        s["entity"] = -1
        s["entity"][:, [0, 7]] = [3, 4]
        s["m"][:, 0] = s["m"][:, 4] = 1
        self.rows = s
        self.result = Result(np.array([100.0]), 0, 0, s)

    def test_conditional_masks_and_temperature(self):
        # Unmasked entries carry large distracting scores.
        action = torch.tensor([[0.0, 1.0, 2.0, 1e8]])
        legal = torch.tensor([[True, True, True, False]])
        slots = torch.tensor([[0, 129, 128, 0]], dtype=torch.uint8)
        target = torch.full((1, 4, 8), 1e8)
        target[0, 1, 0] = 1.0
        target[0, 1, 7] = -1.0
        target[0, 2, 7] = 0.0
        for temperature in (0.4, 1.0, 1e10):
            logs = log_probs(action, target, legal, slots, torch.tensor([temperature]))

            def p(a, t, logs=logs):
                return joint_logp(logs, torch.tensor([a]), torch.tensor([t])).exp().item()

            self.assertAlmostEqual(p(0, -1) + p(1, 0) + p(1, 7) + p(2, 7), 1.0, places=6)
            self.assertAlmostEqual(p(1, 7) / p(1, 0), np.exp(-2 / temperature), places=6)
            self.assertEqual(p(1, 2), 0)
            self.assertEqual(p(3, -1), 0)

    def test_legacy_unknown_is_not_primary(self):
        legacy = np.zeros(len(self.rows), dtype=legacy_dtype(3))
        for name in legacy.dtype.names:
            legacy[name] = self.rows[name]
        teacher = Episode(self.cfg, teacher=replace(self.result, steps=legacy), base=self.base)
        output, metrics = fit_specialists(self.parents, {"s": [teacher]}, "cpu", 11, steps=2)
        self.assertEqual(metrics["teacher_steps"], len(self.rows))
        self.assertEqual(metrics["teacher_target_steps"], 0)
        head = Residual.load(output["s"])
        self.assertFalse(head.flags & TARGETS)
        self.assertFalse(head.target_skill.any())
        self.assertFalse(head.target_context.weight.any())

    def test_distinct_target_preferences_are_learnable(self):
        ep = Episode(self.cfg, teacher=self.result, base=self.base)
        output, metrics = fit_specialists(self.parents, {"s": [ep]}, "cpu", 12, steps=48, lr=0.006)
        model = Residual.load(output["s"])
        self.assertEqual(metrics["active_target_skills"], 2)
        batches, _ = prepare(model, [ep])
        _, _, t = model(*observations(batches["teacher"], torch.arange(1)))
        self.assertEqual(t[0, 1:].argmax(-1).tolist(), [7, 0, 7])
        self.assertEqual(model.target_seen.tolist(), [0.0, 1.0, 1.0, 0.0])

    def test_dagger_uses_queried_skill_and_target(self):
        self.rows["a"] = self.rows["cast"] = 0
        ep = Episode(self.cfg, rollout=self.result)
        data, stats = prepare(self.model, [ep])
        self.assertEqual(stats["dagger_secondary"], len(self.rows) // 2)
        np.testing.assert_array_equal(data["dagger"]["cast"].numpy(), self.rows["label_cast"])
        self.rows["label_cast"][1] = 5
        with self.assertRaisesRegex(ValueError, "cast"):
            prepare(self.model, [ep])

    def test_reject_action_only_ppo_logp(self):
        self.model.set_target_gate(torch.tensor([0.0, 1.0, 1.0, 0.0]))
        self.rows["label"] = self.rows["label_cast"] = -1
        self.rows["lp"] = -np.log(4.0)
        ep = Episode(self.cfg, rollout=self.result, control=replace(self.result, steps=None))
        with self.assertRaisesRegex(ValueError, "off-policy"):
            prepare(self.model, [ep])
        self.rows["lp"] += np.where(self.rows["cast"] == 0, 2.0, 0.0) - np.logaddexp(0.0, 2.0)
        _, stats = prepare(self.model, [ep])
        self.assertLess(stats["trace_error"], 1e-6)
        self.rows["cast"][0] = 0
        with self.assertRaisesRegex(ValueError, "off-policy"):
            prepare(self.model, [ep])

    def test_frame_excludes_label_scores_and_entities(self):
        def pack():
            return pack_input([(self.cfg, self.rows, None, None, None)], 3, 4, 8, 1)

        before = pack()
        for name in (
            "a",
            "cast",
            "label",
            "label_cast",
            "value",
            "target_scores",
            "target",
            "entity",
            "lp",
        ):
            self.rows[name] = 1
        self.assertEqual(pack(), before)
        self.rows["target_mask"][0, 2] = 0
        self.assertNotEqual(pack(), before)


if __name__ == "__main__":
    unittest.main()
