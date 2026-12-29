"""Fast contracts for the target-aware continuation, using only synthetic records."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace as State
import unittest

import numpy as np

from ..bridge.engine import legacy_dtype, validate_targets, dtype
from ..carry import migrate_observations
from ..cost import choose_next, shares
from ..design import schedule, THIRD, FOCUS, LEADS, extra_characters, BUDGET, CRITERIA
from ..evaluation import powered_design
from ..training import supervised_steps, disagreement


def matrix(key, split, seed):
    groups = ("talent", "gear", "joint", "low") if split == "test" else ("talent", "gear", "joint")
    rows = [dict(id=f"{k}{j}", kind=k, hero=j % 2)
            for k in groups for j in range(6 if split == "test" else 4)]
    return list(schedule(key, rows, split, seed).values())


class FocusTests(unittest.TestCase):
    def test_no_fake_targets(self):
        old = np.zeros(5, dtype=legacy_dtype(9))
        old["z"][:, 5] = [1, 2, 8, 0, 1]
        old["mask"].fill(2)
        old["a"].fill(1)
        old["label"].fill(1)
        old["x"][:, 2] = np.arange(5)
        steps = migrate_observations(old, 9)
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps["x"][:, 2].tolist(), [0, 4])
        for name in ("current", "entity", "cast", "label_cast"):
            self.assertTrue((steps[name] == -1).all())
        for name in ("m", "target_mask", "target_scores"):
            self.assertFalse(steps[name].any())
        validate_targets(steps, teacher=True)
        with self.assertRaises(ValueError):
            migrate_observations(steps, 8)
        steps["cast"][0] = 2
        with self.assertRaises(ValueError):
            validate_targets(steps)

    def test_joint_sampling(self):
        steps = np.zeros(1000, dtype=dtype(1))
        steps["id"] = np.arange(1, 1001)
        steps["label"], steps["a"] = 3, 3
        steps["label_cast"][:50] = 1
        self.assertEqual(int(disagreement(steps).sum()), 50)
        selected = []
        for i in range(30):
            s = supervised_steps(steps, 100, np.random.default_rng(i))
            self.assertEqual(len(np.unique(s["id"])), 100)
            self.assertTrue(np.all(np.diff(s["id"]) > 0))
            selected.append(int(disagreement(s).sum()))
        self.assertGreater(np.mean(selected), 6.5)
        self.assertLess(np.mean(selected), 30)
        self.assertEqual(int(disagreement(steps).sum()), 50)

    def test_interventions(self):
        for k in LEADS:
            for seed in range(24):
                for split in ("dev", "test"):
                    items = matrix(k, split, seed)
                    self.assertEqual({t.seconds for t in items if t.waves}, {90, 180, 300})
                    self.assertTrue(all(t.peak <= 8 for t in items))
                    if split == "test":
                        self.assertEqual(Counter(t.seconds for t in items), {90: 8, 180: 8, 300: 8})
                        self.assertEqual(sum(t.takeover > 0 for t in items), 8)
                        for start in range(0, 24, 6):
                            self.assertEqual({t.n for t in items[start:start+6] if not t.waves},
                                             {1, 2, 3, 5, 8})

    def test_training_cpu_fairness(self):
        keys = [*FOCUS, *("other%d" % i for i in range(18))]
        self.assertEqual(sum(48 + extra_characters(k) for k in keys), 1872)
        self.assertEqual(BUDGET, 28800)
        scout = dict(u=dict(uncertainty=0.1, gain=-0.1, mistakes=0.3))
        models = {k: dict(cpu1=[0.1, 0.01], factor=1.0) for k in keys}
        state = dict(specs={k: dict(scout=scout, generation=0, gen_time=45, stale=0)
                            for k in keys},
                     fit_start=0.0, fit_until=15000, cost=dict(models=models, cores=4))
        run = State(state=state, keys=keys, input=State(phase="train", plan=dict(architecture=THIRD)),
                    counts=Counter(), smoke=False, elapsed=lambda: 100)
        p = shares(run)
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertAlmostEqual(sum(p[k] for k in LEADS), 0.45)
        self.assertAlmostEqual(sum(p[k] for k in FOCUS), 0.8)
        for n in range(480):
            k = choose_next(run)
            if n < len(keys):
                self.assertEqual(state["specs"][k]["generation"], 0)
            state["specs"][k]["generation"] += 1
            run.counts[k + "/train_cpu"] += 10 + n % 41
        total = sum(run.counts.values())
        for k in keys:
            self.assertLess(abs(run.counts[k + "/train_cpu"] / total - p[k]), 0.006)
        state["dev_lock"] = "sealed"
        with self.assertRaises(ValueError):
            choose_next(run)

    def test_preregistered_size(self):
        keys = [*LEADS, "other"]
        scenarios = {k: [dict(scene=asdict(s)) for s in matrix(k, "test", 7)] for k in keys}
        plan = dict(architecture=THIRD, lineage={}, compare_proposal=True, scenarios=dict(test=scenarios))
        models = {k: dict(cpu0=[0.01, 0.01], cpu1=[0.01, 0.01], cpu0_takeover=1,
                          cpu1_takeover=1, factor=1.2) for k in keys}
        state = dict(specs={k: dict(dev=dict(required=323)) for k in keys},
                     cost=dict(cores=2, models=models))
        run = State(keys=keys, input=State(phase="dev", plan=plan), state=state, smoke=False)
        files = {k: {f + ".head": f for f in ("previous", "proposal", "v2", "no_targets", "no_history",
                                                "no_config", "no_mechanics")} for k in keys}
        sizes, meta = powered_design(run, 500, files)
        self.assertEqual(len(sizes), len(keys) * 24)
        self.assertGreater(len(meta["targeted"]), 0)
        self.assertIn(meta["targeted"][0][0], LEADS)
        self.assertTrue(all(sizes[tuple(key)] >= 323 for key in meta["targeted"]))
        self.assertEqual((sizes, meta), powered_design(run, 500, files))
        self.assertEqual(CRITERIA["batches"] * CRITERIA["minimum_per_batch"], 600)
        state["test_lock"] = "sealed"
        with self.assertRaises(ValueError):
            powered_design(run, 500, files)
