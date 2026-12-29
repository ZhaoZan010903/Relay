"""Offline protocol checks. All fixtures are invented arrays, never held-out measurements."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ..bridge.engine import dtype
from ..carry import reservoir, keep_steps
from ..design import identity, save
from ..ops.cloud import Campaign
from ..ops.sync_node import tree_meter
from ..sampling.lineage import update, reject_reuse, check_ordinal
from ..training import historical, active, priorities, configuration_novelty


def example(kind, t, g, code):
    return dict(
        kind=kind,
        talent_sha256=t,
        gear_sha256=g,
        profile_sha256=identity(code),
        static=[code * 0.01, 0],
    )


class TestContinual(unittest.TestCase):
    def test_training_novelty(self):
        prior = np.zeros((4, 656), dtype=np.float32)
        prior[1, 309] = 0.5
        current = np.zeros((5, 656), dtype=np.float32)
        current[1, 309] = 0.5
        current[2, 309] = 1.0
        current[3, 571] = 1
        current[4, :53] = 1
        score = configuration_novelty(current, prior)
        np.testing.assert_array_equal(score[[0, 1, 4]], np.zeros(3))
        self.assertTrue(0 < score[2] < score[3] <= 1)
        np.testing.assert_array_equal(
            score, configuration_novelty(current[::-1], prior[::-1])[::-1]
        )
        np.testing.assert_array_equal(configuration_novelty(prior, prior), np.zeros(4))
        with self.assertRaisesRegex(ValueError, "features"):
            configuration_novelty(current[:, 1:], prior)
        current[4, 60] = np.inf
        with self.assertRaisesRegex(ValueError, "features"):
            configuration_novelty(current, prior)

    def test_priority_and_holdout(self):
        scout = {
            k: dict(uncertainty=0.0, gain=0.05, visits=0, mistakes=0.0, novelty=0.0)
            for k in ("familiar", "new", "declined", "other")
        }
        scout["new"]["novelty"] = 1.0
        ledger = dict(
            scout=scout,
            gauge=["familiar", "declined"],
            vector=[0.05, 0.05],
            transfer_vec=[0.05, 0.09],
        )
        keys, p = priorities(ledger)
        by_key = dict(zip(keys, p))
        self.assertGreater(by_key["new"], by_key["familiar"])
        self.assertGreater(by_key["declined"], by_key["familiar"])
        self.assertGreaterEqual(min(p), 0.18 / len(p))
        self.assertAlmostEqual(p.sum(), 1.0)
        rows = {k: dict(hero=i % 2) for i, k in enumerate(keys)}
        run = SimpleNamespace(
            state=dict(specs={"k": ledger}),
            input=SimpleNamespace(phase="train", rows=dict(train={"k": rows})),
        )
        picks = active(run, "k", 2, 88)
        self.assertEqual(picks, active(run, "k", 2, 88))
        self.assertEqual({rows[x]["hero"] for x in picks}, {0, 1})
        run.state["dev_lock"] = "latched"
        with self.assertRaisesRegex(ValueError, "active sampling"):
            active(run, "k", 2, 55)

    def test_bounded_carry_and_exclusions(self):
        with tempfile.TemporaryDirectory() as folder:
            a = np.zeros(48, dtype=dtype(4))
            a["mask"].fill(3)
            a["id"] = 1 + np.arange(len(a))
            a["lp"].fill(-1.0)
            a["label"][-3:] = 1
            root = Path(folder)
            original = root / "train.npz"
            np.savez(original, keys=np.array([["dagger", "train_005"]]), block0=a)
            old = dict(id="train_005", profile_sha256="a" * 64, static=[0.1, 0.2])
            first = root / "first.npz"
            meta = reservoir([original], [old], first, 4, 2, 77, 24)
            blocked = dict(protected_profiles=[], protected_vectors=[])
            current = dict(old, profile_sha256="b" * 64, static=[0.2, 0.3])
            second = root / "second.npz"
            memory = reservoir(
                [original],
                [current],
                second,
                4,
                2,
                787,
                24,
                earlier=(first, meta, blocked),
            )
            self.assertEqual(
                (memory["rows"], memory["older_rows"], memory["dagger"]), (24, 6, 24)
            )
            with np.load(second, allow_pickle=False) as x:
                self.assertEqual(x["tags"][:, 2].tolist(), ["b" * 64, "a" * 64])
                self.assertEqual(x["offsets"].tolist(), [0, 18, 24])
                self.assertFalse(x["steps"]["lp"].any())
            blocked["protected_profiles"].append("a" * 64)
            with self.assertRaises(ValueError):
                reservoir(
                    [original],
                    [current],
                    second,
                    4,
                    2,
                    787,
                    24,
                    earlier=(first, meta, blocked),
                )
            self.assertEqual(
                len(set(keep_steps(a, "dagger", 16, np.random.default_rng(1))["id"])),
                16,
            )
            self.assertTrue(
                np.array_equal(
                    keep_steps(a, "dagger", 16, np.random.default_rng(1)),
                    keep_steps(a, "dagger", 16, np.random.default_rng(1)),
                )
            )

    def test_rollover(self):
        a = example("train", "base", "same", 0)
        b = example("talent", "b", "same", 1)
        c = example("gear", "base", "c", 2)
        d = example("joint", "d", "d", 3)
        e = example("low", "base", "e", 4)
        prior = update(None, dict(train=[a], dev=[b, c], test=[d, e]))
        reject_reuse(
            dict(
                train=[a],
                dev=[example("gear", "base", "f", 5)],
                test=[example("talent", "g", "same", 6)],
            ),
            prior,
        )
        for culprit in (
            b,
            c,
            d,
            e,
            example("train", "b", "f", 5),
            example("train", "new", "e", 5),
            example("train", "new", "new", 4),
            {**a, "profile_sha256": c["profile_sha256"]},
        ):
            with self.subTest(kind=culprit["kind"]), self.assertRaises(ValueError):
                reject_reuse(dict(train=[culprit]), prior)
        with self.assertRaises(ValueError):
            reject_reuse(dict(test=[example("joint", "base", "y", 9)]), prior)
        nxt = update(
            prior, dict(train=[a], dev=[], test=[example("joint", "f", "ff", 5)])
        )
        for letter in ("b", "f"):
            with self.assertRaises(ValueError):
                reject_reuse(dict(train=[example("train", letter, "new", 8)]), nxt)

    def test_seeds(self):
        check_ordinal(100000, [110000, 210000])
        for n in (90000, 100000, 100005, 100010):
            with self.assertRaises(ValueError):
                check_ordinal(n, [90000, 100010])

    def test_supervised_history(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            file = root / "bases" / "demo" / "supervised.npz"
            file.parent.mkdir(parents=True)
            bank = np.zeros(8, dtype=dtype(4))
            bank["mask"] = 3
            bank["a"] = 1
            bank["label"] = 0
            for key in ("lp", "value", "target", "q"):
                bank[key] = 0.5
            old = dict(id="train_003", profile_sha256="f" * 64, static=[0.2, 0.6])
            src = root / "source.npz"
            np.savez(
                src,
                keys=np.array([["teacher", "train_003"], ["dagger", "train_003"]]),
                block0=bank,
                block1=bank,
            )
            info = reservoir([src], [old], file, 4, 2, 592, 10)
            self.assertEqual(info["rows"], 10)
            self.assertEqual(info["teacher"] + info["dagger"], 10)
            run = SimpleNamespace(
                input=SimpleNamespace(
                    phase="train",
                    plan={"lineage": {"records": {"demo": {"memory": info}}}},
                    root=root,
                    schemas={"demo": {"features": [0] * 4}},
                ),
                state={},
                model=lambda k, x: root / x,
            )
            values = historical(run, "demo")
            self.assertTrue(all(e.control is None for e in values))
            self.assertIsNotNone(values[0].teacher)
            self.assertIsNotNone(values[1].rollout)
            self.assertEqual(len(values[1].rollout.score), 0)
            for f in ("lp", "value", "target", "q"):
                self.assertFalse(values[1].rollout.steps[f].any())
            run.input.phase = "dev"
            with self.assertRaises(ValueError):
                historical(run, "demo")
            run.input.phase = "train"
            file.write_bytes(file.read_bytes() + b"!")
            with self.assertRaises(ValueError):
                historical(run, "demo")
            for role, cid in (
                ("dagger", "test_003"),
                ("teacher", "dev_003"),
                ("ppo", "train_003"),
            ):
                np.savez(src, keys=np.array([[role, cid]]), block0=bank)
                with self.assertRaises(ValueError):
                    reservoir([src], [old], file, 4, 2, 592, 10)
            bank["label"] = 4
            np.savez(src, keys=np.array([["dagger", "train_003"]]), block0=bank)
            with self.assertRaises(ValueError):
                reservoir([src], [old], file, 4, 2, 592, 10)

    def test_local_monitor(self):
        import os

        s = tree_meter(os.getpid())
        self.assertGreaterEqual(s["processes"], 1)
        self.assertGreaterEqual(s["cpu_seconds"], 0)

    def test_interrupted_request_never_reuses_another_gpu_result(self):
        from ..ops.cloud import ACCELERATORS
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            save(root / "delivery.json", {"protocol": "c" * 64})
            c = Campaign(root, "no-network")
            c.persist(phase="allocating", requested="L4",
                      attempts=[dict(gpu="G4", high=False, result="timeout")])
            c.cli_call = Mock(return_value=(1, "not found"))
            c.unresolved_gpu_absent = Mock(return_value=False)
            c.acquire = Mock(side_effect=RuntimeError("test stop before allocation"))
            with self.assertRaisesRegex(ValueError, "unresolved allocation"):
                c.run()
            c.unresolved_gpu_absent.assert_called_once_with("L4")
            c.acquire.assert_not_called()
            c.unresolved_gpu_absent.return_value = True
            with self.assertRaisesRegex(RuntimeError, "test stop before allocation"):
                c.run()
            self.assertEqual(ACCELERATORS[c.control["skip"]], ("T4", True))
            self.assertEqual(c.control["attempts"][-1]["gpu"], "L4")
            self.assertEqual(c.control["attempts"][-1]["result"], "interrupted")

    def test_reattach_first_request_and_status_privacy(self):
        from ..ops.status import status
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            save(root / "delivery.json", {"protocol": "c" * 64})
            save(root / "panel/protocol.json", {"budget_s": 28800, "specs": {"rogue": {}}})
            c = Campaign(root, "no-network")
            c.persist(phase="allocating", requested="H100",
                      pending_request=dict(gpu="H100", high=True, index=0))
            c.cli_call = Mock(return_value=(0, "ready"))
            c.usage = Mock()
            c.upload = Mock(side_effect=RuntimeError("test stop before upload"))
            c.acquire = Mock()
            with self.assertRaisesRegex(RuntimeError, "test stop before upload"):
                c.run()
            c.acquire.assert_not_called()
            self.assertTrue(c.control["high_mem"])
            self.assertEqual(c.control["attempts"][0]["result"], "ready")
            save(root / "progress.json", {"session_phase": "run", "progress":
                                         {"s": 5, "test": 20, "score": "withheld"}})
            summary = status(root)
            self.assertEqual(summary["run"], {"s": 5, "test": 20})
            self.assertNotIn(c.control["name"], str(summary))
            self.assertNotIn("withheld", str(summary))

    def test_file_transport_recovery(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            c = Campaign.__new__(Campaign)
            c.logs = root
            c.tag = "sample"

            def mock(kind, args, timeout):
                if kind == "exec":
                    return 124, ""
                self.assertEqual(kind, "download")
                save(
                    args[1],
                    dict(
                        id=3,
                        since=2,
                        index="f" * 64,
                        parts=[["sample-r0003-000.bin", 10, "f" * 64]],
                    ),
                )
                return 0, ""

            c.cli_call = Mock(side_effect=mock)
            found = c.execute("pass", timeout=1, grace=1, receipt=3)
            self.assertEqual(found["id"], 3)
            self.assertEqual(c.cli_call.call_count, 2)
            self.assertIsNone(c.lookup_receipt(4))


if __name__ == "__main__":
    unittest.main()
