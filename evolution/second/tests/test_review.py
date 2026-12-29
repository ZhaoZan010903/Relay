"""Adversarial tests for the independent audit. No campaign files are used."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from dataclasses import asdict

import numpy as np

from ..design import Scene, digest, identity, save
from ..bridge.engine import dtype
from ..review import manifest_audit, capacity, exposure
from ..review.check_archive import match
from ..review.diagnostics import within_scene, extras_compare


def make_panel(path, alter=""):
    """Synthesise a complete schedule for an invented actor with a 2-D condition vector."""
    path.joinpath("train/fixture").mkdir(parents=True)
    save(path / "static.json", {"columns": ["a", "b"]})
    plan = dict(
        dry=False,
        features=2,
        minimum=300,
        specs={"fixture": {}},
        scenarios={},
        static_hash=digest(path / "static.json"),
    )
    splits = dict(
        train={"s1": 1, "anchor": 1, "pair": 14, "lhs": 16, "sobol": 16},
        dev={"talent": 4, "gear": 4, "joint": 4},
        test={"talent": 6, "gear": 6, "joint": 6, "low": 6},
    )
    i = 0
    for split, groups in splits.items():
        items, cases, files = [], [], {}
        for kind, repeats in groups.items():
            for position in range(repeats):
                i += 1
                cid = f"{split}_{len(items):03d}"
                scene = Scene("fixture", cid, 1, 180)
                hero = position % 2
                cases.append(dict(scene=asdict(scene), hero=hero, kind=kind))
                name = "fixture/" + cid
                payload = f"name={cid}\n".encode()
                tip = [1 if kind in ("gear", "low") else i]
                gear = {"value": 1 if kind == "talent" else i}
                vec = [i / 100, float(hero)]
                ilvl = 299.5 if kind == "low" else 333.5
                if split == "test" and kind == "joint" and position == 0:
                    if alter == "previous_dev":
                        tip = [49]
                    if alter == "same_gear":
                        gear = {"value": 2}
                    if alter == "float":
                        vec[0] = float("nan")
                    if alter == "floor":
                        ilvl = 270
                    if alter == "profile":
                        payload = b"name=train_000\n"
                f32 = np.asarray(vec, dtype="<f4").tobytes()
                if alter == "bytes" and i == 48:
                    f32 = np.zeros(2, "<f4").tobytes()
                files[name + ".f32"] = f32
                files[name + ".simc"] = payload
                items.append(
                    dict(
                        id=cid,
                        hero=hero,
                        kind=kind,
                        ilvl=ilvl,
                        static=vec,
                        ranks=tip,
                        items=[],
                        gear=gear,
                        sets=[],
                        effects=[],
                        talent_sha256=identity(tip),
                        gear_sha256=identity([[], gear, [], []]),
                        profile=name + ".simc",
                        profile_sha256=hashlib.sha256(payload).hexdigest(),
                    )
                )
        files["manifest.json"] = json.dumps(
            dict(specs={"fixture": items}, width=2)
        ).encode()
        plan["scenarios"][split] = {"fixture": cases}
        if split == "train":
            for name, data in files.items():
                (path / "train" / name).write_bytes(data)
        else:
            with zipfile.ZipFile(path / (split + ".zip"), "w") as z:
                for name, data in files.items():
                    z.writestr(name, data)
    return plan


def cost_fixture(path, extra=True):
    state = {"phase": "complete", "protocol": "mock"}
    for split in ("test", "extra") if extra else ("test",):
        primary = split == "test"
        arms = ["native", "v1", "v2"] if primary else ["native", "v2"]
        mapping = [0, 2, 1] if primary else [0, 1]
        times = np.array([[1.0, 2.0, 7.0]] * 3 if primary else [[0.5, 0.25]])
        row = dict(
            key="fixture",
            scene=dict(cid="test_000"),
            seeds=[2, 7, 13] if primary else [29],
            n=5,
            calls=arms,
            index=mapping,
            arms=arms,
            id=0,
        )
        lock = path / (split + ".lock.json")
        save(lock, dict(entries=[row]))
        file = path / (split + ".npz")
        np.savez(file, **{"0_cpu": times})
        state[split + "_done"] = 1
        state[split + "_lock"] = digest(lock)
        state[split + "_receipts"] = [
            dict(sha=digest(file), path=file.name, begin=0, end=1)
        ]
    spec = dict(
        key="fixture",
        cases=[dict(cid="test_000", pairs=15, scene=dict(takeover=45))],
        required=215,
        counts=dict(test_cpu=30.75 if extra else 30.0),
    )
    data = dict(
        cpu=dict(sim_cores=6.0),
        specs={"fixture": spec},
        class_averages=dict(all=dict(retest_pairs=645)),
    )
    return state, data


class TestReview(unittest.TestCase):
    def test_unpooled_replication_is_portable(self):
        a = dict(
            cid="a", variance=0.0006, pairs=219, formal=False, passed=None, gain=-0.2
        )
        b = dict(a, cid="b", gain=0.08)
        spec = dict(
            key="sample",
            cases=[a, b],
            extras=[dict(a, pairs=81), dict(b, pairs=81, gain=-0.04)],
        )
        result = json.loads(json.dumps(extras_compare([spec]), allow_nan=False))
        self.assertEqual(result["signs"], 1)
        self.assertEqual(result["primary"]["pairs"], 438)
        self.assertEqual(result["confirm"]["pairs"], 162)
        self.assertEqual(result["n"], 2)

    def test_descriptive_tail_pairs(self):
        from ..bridge.engine import METRICS

        m = np.zeros((3, 3), METRICS)
        x = np.arange(9).reshape(3, 3)
        m["actions"] = 9 - x
        m["overflow"][:, :, 0] = x
        m["gained"][:, :, 0] = 9 - x
        ref = x.astype(float) + 20
        a = within_scene(dict(native=ref, v2=ref * (1.4 - x * 0.1)), dict(v2=m))
        self.assertEqual(a["pairs"], 9)
        self.assertEqual(a["lower"]["pairs"], 3)
        self.assertEqual(a["upper"]["pairs"], 2)
        self.assertAlmostEqual(a["lower"]["nonwait"], 2)
        self.assertAlmostEqual(a["lower"]["waste"][0], 7 / 9)
        self.assertIsNone(a["upper"]["waste"][1])
        self.assertAlmostEqual(a["upper"]["nonwait"], 8.5)
        self.assertAlmostEqual(
            a["gain"], float((ref * (1.4 - x * 0.1)).mean() / ref.mean() - 1)
        )

    def test_mask_and_replay_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            bases, bank = path / "bases/fixture", path / "replay/fixture"
            bases.mkdir(parents=True)
            bank.mkdir(parents=True)
            save(
                bases / "schema.json",
                dict(actions=["wait", "one", "two", "unused"], features=["x"]),
            )
            a = np.zeros(3, dtype=dtype(1))
            a["mask"] = [3, 7, 5]
            a["label"] = [1, 1, 0]
            a["a"] = [1, 2, 0]
            a["z"][0, 40] = 0.25
            a["z"][2, 255] = 1.5
            a["hist"][2, :, 7] = 1

            def collect():
                dst = bank / "chunk.npz"
                np.savez(
                    dst,
                    keys=np.array([["teacher", "c0"], ["dagger", "c1"]]),
                    block0=a[:1],
                    block1=a[1:],
                )
                st = dict(evidence={"chunk": digest(dst)}, labels=2)
                return exposure.summarize(path, path, "fixture", st, {"c0", "c1"})

            result = collect()
            self.assertEqual(
                (result["rows"], result["legal"], result["labeled"], result["missing"]),
                (3, 3, 2, 1),
            )
            self.assertEqual(result["actions"][1]["disagree"], 1)
            self.assertEqual(result["actions"][2]["taken"], 1)
            self.assertTrue(
                all(
                    result["signals"][k] == 1
                    for k in ("dot", "history", "haste_change")
                )
            )
            a["label"][1] = 3
            with self.assertRaisesRegex(ValueError, "illegal supervision"):
                collect()
            a["label"][1] = 1
            a["mask"][2] = 1
            with self.assertRaisesRegex(ValueError, "nondecision"):
                collect()
            a["mask"][2] = 5
            a["x"][1, 0] = np.inf
            with self.assertRaisesRegex(ValueError, "missing observation"):
                collect()

    def test_controlled_holdouts_and_tampering(self):
        for alter, reason in [
            ("", ""),
            ("previous_dev", "holdout axis"),
            ("same_gear", "holdout axis"),
            ("float", "condition vector"),
            ("floor", "equipment floor"),
            ("profile", "profile reused"),
            ("bytes", "condition vector"),
        ]:
            with self.subTest(alter=alter), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                plan = make_panel(path, alter)
                if alter:
                    with self.assertRaisesRegex(ValueError, reason):
                        manifest_audit.verify_inputs(path, plan)
                else:
                    audit = manifest_audit.verify_inputs(path, plan)
                    self.assertEqual(
                        audit["counts"],
                        dict(rows=84, static_fields=168, repeated_vectors=0),
                    )
                    self.assertEqual(
                        audit["splits"]["test"]["fixture"]["roles"]["low"], 6
                    )

    def test_disjoint_usage(self):
        for extra in (False, True):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                state, data = cost_fixture(path, extra)
                checked = capacity.estimate(path, path, state, data)
                self.assertEqual(checked["project"]["both"]["pairs"], 15)
                self.assertEqual(checked["project"]["normal"]["cells"], 0)
                self.assertEqual(checked["project"]["takeover"]["pair_cpu"], 9.0)
                self.assertEqual(checked["project"]["both"]["all_cpu"], 30.0)
                self.assertEqual(
                    checked["specs"]["fixture"]["replication_cpu"],
                    0.75 if extra else 0.0,
                )
                self.assertAlmostEqual(
                    checked["project"]["both"]["wall_h"], 9 / 15 * 645 / (3600 * 6)
                )
                data["specs"]["fixture"]["counts"]["test_cpu"] += 10
                with self.assertRaisesRegex(ValueError, "mismatched CPU ledger"):
                    capacity.estimate(path, path, state, data)
                (path / "test.npz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "measurement receipt"):
                    capacity.test_costs(path, state)
                state["phase"] = "test"
                with self.assertRaisesRegex(ValueError, "matrix not closed"):
                    capacity.test_costs(path, state)

    def test_offline_recheck(self):
        expected = {"valid": True, "proof": [{"n": 12, "p": 0.12345}]}
        match({"valid": True, "proof": [{"n": 12, "p": 0.12345 + 1e-12}]}, expected)
        for actual in [
            {"valid": 1, "proof": expected["proof"]},
            {"valid": True, "proof": [{"n": 11, "p": 0.12345}]},
            {"valid": True, "proof": [{"n": 12, "p": float("nan")}]},
            dict(expected, extra=True),
        ]:
            with self.assertRaisesRegex(ValueError, "inconsistent summary"):
                match(actual, expected)
