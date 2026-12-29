"""Quick CPU-only invariants with synthetic numbers, no private split reads."""

from __future__ import annotations
from dataclasses import asdict, replace
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..design import schedule, Scene, Inputs, TARGETS, check_manifest, identity
from ..selection import decide, duel_stats, balanced_steps
from ..evaluation import check_prefix, unique, plan_entries
from ..scores import aggregate, paired, required, verify_gate
from ..bridge.engine import METRICS


def samples():
    return [
        dict(id=f"test_{j:03d}", kind=["talent", "gear", "joint", "low"][j // 6], hero=j % 2)
        for j in range(24)
    ]


def fixtures():
    data = samples()
    scenarios = schedule("pilot", data, "test", 130412)
    plan = dict(
        nonce=846959,
        scenarios={"test": {"pilot": [dict(**r, scene=asdict(scenarios[r["id"]])) for r in data]}},
    )
    return SimpleNamespace(smoke=False, keys=["pilot"], input=SimpleNamespace(plan=plan))


class TestDesign(unittest.TestCase):
    def test_balance(self):
        data = samples()
        for nonce in range(72):
            scenes = list(schedule("actor", data, "test", 10001 + nonce).values())
            self.assertEqual(len(set(s.uid for s in scenes)), 24)
            for i in range(4):
                g = scenes[6 * i : 6 * i + 6]
                self.assertEqual(set(s.n for s in g if not s.waves), set(TARGETS))
                self.assertEqual(sum(bool(s.takeover) for s in g), 2)
                self.assertEqual({s.potion for s in g}, {None, True, False})
                self.assertEqual(sum(bool(s.waves) for s in g), 1)
                self.assertEqual(set(s.peak <= 8 for s in g), {True})
                self.assertEqual({v.lust < 0 for v in g}, {True, False})
                self.assertEqual({s == Scene.load(asdict(s)) for s in g}, {True})

    def test_no_lookahead(self):
        s = Scene("a", "b", 1, 90)
        x = SimpleNamespace(phase="test", dry=False, row=lambda a: {}, scenes={"test": {"a": {"b": s}}})
        for seed, kw in [
            (34_000_000_001, {}),
            (110_000_000_001, {"record": "learn"}),
            (110_000_000_001, {"temperature": 1.0}),
            (110_000_000_001, {"arm": "teacher"}),
            (110_000_000_001, {"record": "cf"}),
            (110_000_000_001, {"head": Path("other")}),
        ]:
            with self.assertRaises(ValueError):
                Inputs.job(x, s, seed, 2, **kw)
        with self.assertRaises(ValueError):
            Inputs.job(x, replace(s, lag=51), 110_000_000_009, 2)

    def test_effective_not_filename(self):
        sample = {"items": [2], "gear": [3], "sets": [1], "effects": [2], "ranks": {"1": 2}}
        sample.update(talent_sha256=identity({"1": 2}), gear_sha256=identity([[2], [3], [1], [2]]))
        seen = check_manifest([sample], set(), None, "train")
        for kind in ["talent", "gear", "low", "joint"]:
            with self.assertRaises(ValueError):
                check_manifest([{**sample, "kind": kind, "profile": "other.simc"}], seen, seen, "test")

    def test_reservation(self):
        run = fixtures()
        arms = ["v2", "no_history", "no_config", "no_mechanics"]
        files = {"pilot": {r + ".head": r for r in arms}}
        rows = plan_entries(run, "test", files, 4096)
        windows = []
        self.assertEqual(sum(len(e["arms"]) > 3 for e in rows), 4)
        for supplemental in (True, False):
            for r in plan_entries(run, "test", files, 4096, extra=supplemental):
                self.assertEqual(r["n"], 1365 if r["scene"]["takeover"] else 4096)
                for b in r["seeds"]:
                    windows.append((b, b + r["stride"] * (r["n"] - 1) + 1))
        windows.sort()
        self.assertTrue(all(q[1] < r[0] for q, r in zip(windows, windows[1:])))
        self.assertLess(windows[-1][-1], 130_000_000_000)

    def test_reuse(self):
        names = ["native", "v1", "leader", "bc", "s1", "damped"]
        f = {k + ".head": s for k, s in zip(names[2:], [3, 3, 4, 2])}
        unique_keys, idx = unique(names, f)
        self.assertEqual(unique_keys, ["native", "v1", "leader", "s1", "damped"])
        self.assertEqual(idx, [0, 1, 2, 2, 3, 4])

    def test_prefix(self):
        s = Scene("x", "y", 2, 90, takeover=19)
        m = np.zeros(2, dtype=METRICS)
        m["takeover_time"] = 19
        r = SimpleNamespace(metrics=m)
        for key in ["prefix_damage", "prefix_calls", "prefix_potion_used", "takeover_time"]:
            b = m.copy()
            b[key][1] += 1
            with self.assertRaises(ValueError):
                check_prefix(s, [r, SimpleNamespace(metrics=b)])


class TestSelection(unittest.TestCase):
    def test_equal_fight_sampling(self):
        s = np.empty(300, dtype=[("id", "<i4")])
        s["id"] = 1
        s["id"][0] = 0
        s["id"][-1] = 2
        chosen = balanced_steps(s, 30, np.random.default_rng(4))
        self.assertEqual(set(chosen["id"]), {0, 1, 2})
        self.assertLessEqual(len(chosen), 30)

    def test_promotion(self):
        ctrl = np.ones((5, 100)) * 100.0
        passing = duel_stats(ctrl * 1.01, ctrl, ctrl)
        failing = duel_stats(ctrl * 0.95, ctrl, ctrl)
        zero = np.zeros(5)
        fresh = np.ones(5) * 0.01
        self.assertTrue(decide(passing, passing, zero, fresh))
        self.assertFalse(decide(passing, failing, zero, fresh))
        fresh[-1] = -0.09
        self.assertFalse(decide(passing, passing, zero, fresh))

    def test_gate(self):
        verify_gate()
        ref = np.full((3, 200), 100.0)
        seeds = [10, 500, 900]
        self.assertTrue(paired(ref, ref * 1.01, seeds, 648, 0.001)["passed"])
        self.assertIsNone(paired(ref, ref * 1.01, seeds, 648, 0.1)["passed"])
        self.assertIsNone(paired(ref[:, :199], ref[:, :199] * 2, seeds, 648, 0.0)["passed"])
        self.assertIsNone(paired(ref, ref * 1.01, seeds, 648, 0.001, eligible=False)["passed"])
        self.assertFalse(paired(ref, ref * 1.004, seeds, 648, 0.001)["passed"])
        with self.assertRaises(ValueError):
            paired(ref, ref * 2, [1, 1, 1], 648, 0.0)
        a = ref * 1.02
        a[2] = 99.99
        self.assertFalse(paired(ref, a, seeds, 648, 0.001)["tests"]["batches_positive"])
        self.assertGreater(required(0.07, 648), 200)
        groups = [paired(ref, ref * i, seeds, 648, 0.0) for i in (0.95, 1.01)]
        almost = aggregate(groups)
        self.assertAlmostEqual(almost["gain"], -0.02)
        self.assertAlmostEqual(almost["drop_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
