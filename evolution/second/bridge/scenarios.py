"""End-to-end examples using local smoke fixtures, including mid-fight takeover."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .engine import DEST, Pool, Task, check, digest, read, save
from .parity import OUTPUT, PANEL, identical, same


def secondary_only(pool):
    """Check a real execute threshold when only an add can receive the skill."""
    import torch

    from ..learner.model import Residual
    from .target_checks import CAMPAIGN, WAVES

    key = "monk_windwalker"
    path = CAMPAIGN / "panel/train" / key / "train_001.simc"
    model = CAMPAIGN / "archive/run/models" / key
    schema = read(CAMPAIGN / "panel/bases" / key / "schema.json")
    action = schema["actions"].index("touch_of_death")
    t = Task(
        "core",
        path,
        1,
        90,
        30_856_123_000,
        1,
        mode="teacher",
        record="learn",
        width=len(schema["features"]),
        natural=True,
        waves=WAVES,
        lag_ms=50,
        lust=-1,
    )
    diagnostic = Residual.load((model / "v2.head").read_bytes())
    with torch.no_grad():
        diagnostic.output.bias[action] += 128
        seen = torch.zeros_like(diagnostic.target_seen)
        seen[action] = 1
        diagnostic.set_target_gate(seen)
    with TemporaryDirectory(dir=DEST) as folder:
        head = Path(folder) / "diagnostic.head"
        head.write_bytes(diagnostic.dump())
        pure = replace(
            t, mode="pure", actor=model / "v1.rly", head=head, static=path.with_suffix(".f32")
        )
        native, teacher, actor = pool.run([replace(t, mode="off", record="summary"), t, pure])
    check(same(native, teacher), "threshold probe changed the fight")
    evidence = {"seed": t.last_seed, "profile": digest(path), "skill": "touch_of_death"}
    for name, run in (("teacher", teacher), ("actor", actor)):
        s = run.steps
        uses = np.flatnonzero(s["a"] == action)
        check(len(uses) == 1, "threshold skill missing")
        i = int(uses[0])
        current, cast, mask = int(s["current"][i]), int(s["cast"][i]), int(s["target_mask"][i, action])
        check(
            current == 0
            and cast > 0
            and not (mask & 1)
            and (mask & (1 << cast))
            and s["current"][i + 1] == current
            and s["m"][i, cast * 10 + 2] == 1,
            "threshold not enforced per enemy",
        )
        evidence[name] = {
            "seconds": float(s["x"][i, 0]),
            "mask": mask,
            "primary": current,
            "cast": cast,
            "entity": int(s["entity"][i, cast]),
        }
    return evidence


def run():
    key = "mage_fire"
    folder = PANEL / key
    schema = read(folder / "schema.json")
    t = Task(
        "core",
        folder / "H0-base.simc",
        1,
        90,
        30_852_001_000,
        2,
        folder / "initial.rly",
        "learn",
        width=len(schema["features"]),
    )
    record = {"binary": digest(DEST / "simc-core"), "seed": t.base, "fixed": []}
    with Pool(DEST, 1, workspace=DEST) as pool:
        base = pool.call(t)
        dag = pool.call(replace(t, record="dagger", queries=12))
        check(
            identical(base, dag, ("x", "z", "a", "mask", "hist", "target", "prior", "lp")),
            "DAgger changed behaviour",
        )
        check(np.all(dag.metrics["labels"] > 0), "empty active labels")
        record["dagger"] = {
            "queries": dag.metrics["queries"].tolist(),
            "labels": dag.metrics["labels"].tolist(),
        }
        for pot in (False, True):
            cut = replace(t, takeover=25, potion=pot)
            native = pool.call(replace(cut, mode="off", record="summary", actor=None))
            pure = pool.call(cut)
            tagged = pool.call(replace(cut, record="dagger"))
            check(
                identical(pure, tagged, ("x", "z", "hist", "a", "mask", "prior", "target", "lp")),
                "prefix relabel changed trajectory",
            )
            for field in ("takeover_time", "prefix_calls", "prefix_damage", "prefix_potion_used"):
                check(np.array_equal(pure.metrics[field], native.metrics[field]), "prefix mismatch")
            record["potion_" + str(pot)] = {
                field: pure.metrics[field].tolist()
                for field in (
                    "takeover_time",
                    "prefix_calls",
                    "prefix_damage",
                    "prefix_potion_used",
                    "potion_used",
                )
            }
        memory = pool.call(replace(t, memory=False))
        check(same(base, memory) and not memory.steps["hist"].any(), "memory switch")
        for n, length in [(1, 90), (2, 180), (3, 300), (5, 90), (8, 180)]:
            run = replace(t, targets=n, seconds=length, count=1, natural=True)
            result = pool.call(run)
            check(np.all(result.steps["z"][:, 5] == n), "target count")
            check(
                np.all(result.steps["x"][:, 2] == 0) and np.all(result.steps["x"][:, 1] % 5 == 0),
                "exact horizon",
            )
            check(np.all(result.steps["x"][result.steps["x"][:, 0] < 10, 1] == 150), "opening time leak")
            record["fixed"].append({"targets": n, "length": length, "decisions": result.decisions})
        waves = replace(t, seconds=95, waves=((12, 17, 3), (45, 20, 7)), lag_ms=40, lust=35)
        wave = pool.call(waves)
        check(identical(wave, pool.call(waves), ("x", "z", "a", "hist")), "unstable waves")
        check(np.array_equal(np.unique(wave.steps["z"][:, 5]), [1, 4, 8]), "missing waves")
        check(
            np.all(
                (wave.metrics["wave_time"] >= 12)
                & (wave.metrics["wave_time"] < 29)
                & (wave.metrics["wave_damage"] > 0)
                & (wave.metrics["wave_buffs"] > 0)
            ),
            "missing inherited state",
        )
        z = wave.steps["z"]
        check(not (z[z[:, 0] < 35, 3] > 0).any() and (z[z[:, 0] >= 35, 3] > 0).any(), "lust trigger")
        off = pool.call(replace(waves, lust=-1))
        check(not (off.steps["z"][:, 3] > 0).any(), "lust disabled")
        teacher = pool.call(replace(waves, mode="teacher", actor=None))
        native = pool.call(replace(waves, mode="off", record="summary", actor=None))
        check(same(teacher, native), "teacher waves diverged")
        record["waves"] = {
            k: wave.metrics[k].tolist() for k in wave.metrics.dtype.names if k.startswith("wave_")
        }
        record["waves"]["targets"] = np.unique(z[:, 5]).tolist()
        record["waves"]["native"] = native.score.tolist()
        record["waves"]["teacher"] = teacher.score.tolist()
        record["waves"]["pure"] = wave.score.tolist()
        record["waves"]["lust_off"] = off.score.tolist()
        record["secondary_only"] = secondary_only(pool)
    save(OUTPUT / "scenarios.json", record)
    print(record)


if __name__ == "__main__":
    run()
