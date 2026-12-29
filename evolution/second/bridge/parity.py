"""Offline smoke seeds only. Compare archived queue, baseline SimC, and isolated probes."""

import argparse
import struct
import zlib
from dataclasses import replace

import numpy as np

from evolution.arena.parity import reference

from .build import FROZEN, HASHES, REF, ROOT
from .engine import DEST, Pool, Task, check, digest, read, save

PANEL = ROOT / "out/arena/panel"
OUTPUT = ROOT / "out/v3/bridge"
OUTPUT.mkdir(parents=True, exist_ok=True)


def same(a, b):
    return np.array_equal(a.score, b.score)


def identical(a, b, keys):
    return same(a, b) and all(np.array_equal(a.steps[k], b.steps[k]) for k in keys)


def one(pool, key, group, h, ix):
    folder = PANEL / key
    width = len(read(folder / "schema.json")["features"])
    base = Task(
        group,
        folder / f"H{h}-base.simc",
        3 if h else 1,
        90,
        30_851_010_000 + ix * 500,
        2,
        mode="off",
        width=width,
    )
    baseline = pool.call(base)
    check(np.array_equal(baseline.score, reference(base)), f"{key} baseline")
    teacher = replace(base, mode="teacher", record="learn")
    idle = pool.call(replace(teacher, extended=False))
    full = pool.call(replace(teacher, record="full_learn"))
    demo = pool.call(teacher)
    check(
        identical(idle, demo, ("x", "mask", "a", "current", "cast", "target_mask"))
        and same(demo, full)
        and not idle.steps["m"].any()
        and not idle.mechanism["counters"][:, :8].any(),
        "new probe changed teacher",
    )
    free = full.steps[(full.steps["mask"] & (full.steps["mask"] - 1)) != 0]
    check(
        np.array_equal(free, demo.steps) and np.array_equal(full.mechanism, demo.mechanism),
        "forced trace changed teacher history",
    )
    check(same(baseline, demo), "teacher changed native outcome")
    names = read(folder / "schema.json")["features"]
    hp = [
        i for i, name in enumerate(names) if name.startswith("target_") and name.endswith("_health_pct")
    ]
    check(np.all(full.steps["x"][:, hp] % 10 == 0), "precise health exposed")
    check(
        np.all(full.steps["a"] == full.steps["label"])
        and np.array_equal(full.steps["cast"], full.steps["label_cast"]),
        "teacher label",
    )
    check(len(full.steps) == full.decisions, "full trace missing")
    info = {
        "key": key,
        "h": h,
        "seed": base.base,
        "count": base.count,
        "reference": True,
        "teacher_same": same(baseline, demo),
        "teacher_steps": len(demo.steps),
        "full_steps": len(full.steps),
        "teacher_extension_same": True,
    }
    if not info["teacher_same"]:
        info.update(native=baseline.score.tolist(), teacher=demo.score.tolist())
    actor = folder / "initial.rly"
    info["actor_fixture"] = "initial" if actor.exists() else "synthetic"
    if not actor.exists():
        schema = read(folder / "schema.json")
        actions = len(schema["actions"])
        weights = np.zeros(2 * width + width + 1 + 2 + 2 * actions, dtype="<f4")
        weights[-2 * actions : -actions] = -np.arange(actions)
        weights[-2 * actions] = -100
        raw = struct.pack("<6I", width, 1, 1, actions, schema["schema_id"], 0) + weights.tobytes()
        actor = DEST / (key + ".smoke.rly")
        actor.write_bytes(b"RLYACT01" + raw + struct.pack("<I", zlib.crc32(raw)))
    if actor.exists():
        pure = replace(teacher, mode="pure", actor=actor)
        greedy = pool.call(pure)

        idle = pool.call(replace(pure, extended=False))
        check(identical(idle, greedy, ("x", "mask", "a", "prior")), "probe changed pure")
        forked = pool.call(replace(pure, record="dagger"))
        check(
            identical(greedy, forked, set(greedy.steps.dtype.names) - {"label", "label_cast"})
            and np.array_equal(greedy.mechanism, forked.mechanism),
            "expert changed trajectory",
        )
        cut = replace(pure, takeover=25, potion=bool(h))
        prefix = pool.call(replace(cut, mode="off", record="summary", actor=None))
        learned = pool.call(cut)
        original = np.array(
            [
                pool.call(
                    replace(
                        cut,
                        mode="off",
                        record="summary",
                        actor=None,
                        takeover=0,
                        count=1,
                        base=cut.base + 2 * i,
                    )
                ).score[0]
                for i in range(cut.count)
            ]
        )
        check(np.array_equal(prefix.score, original), "off prefix hook changed outcome")
        for field in ("takeover_time", "prefix_calls", "prefix_damage", "prefix_potion_used"):
            check(
                np.array_equal(prefix.metrics[field], learned.metrics[field]),
                "mismatched prefix " + field,
            )
        info["prefix_same"] = True
        info["takeover_seeds"] = [cut.base + 2 * i + 1 for i in range(cut.count)]
        info["prefix_potion_used"] = learned.metrics["prefix_potion_used"].tolist()
        info["prefix_calls"] = learned.metrics["prefix_calls"].tolist()
        info["potion"] = learned.metrics["potion_used"].tolist()
        info["prefix_damage"] = learned.metrics["prefix_damage"].tolist()
        info["takeover_time"] = learned.metrics["takeover_time"].tolist()
        check(not learned.steps["hist"][0].any(), "prefix history leak")
        check(np.all(greedy.metrics["overflow"] >= 0), "negative overflow")
        for i in range(1, pure.count + 1):
            s = greedy.steps[greedy.steps["id"] == i]
            check(
                len(s) and not s["hist"][0].any() and np.array_equal(s["hist"][1:, 0, 0], s["a"][:-1]),
                "history leakage",
            )
        info.update(
            actor_steps=len(greedy.steps),
            actor_same=True,
            queries=int(forked.metrics["queries"].sum()),
            labels=int(forked.metrics["labels"].sum()),
            overflow=greedy.metrics["overflow"].sum(axis=0).tolist(),
        )
    return info


def audit(groups):
    roster = read(PANEL / "roster.json")["specs"]
    for g in groups:
        check(
            digest(FROZEN / "bin" / REF[g]) == HASHES[g]
            and digest(DEST / ("simc-" + g)) == read(DEST / g / "receipt.json")["binary"],
            "binary changed",
        )
    with Pool(DEST, 1, workspace=DEST) as pool:
        for g in groups:
            rows = []
            for ix, key in enumerate(sorted(roster)):
                if roster[key]["group"] != g:
                    continue
                for h in (0, 1):
                    try:
                        row = one(pool, key, g, h, ix * 2 + h)
                    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
                        row = {"key": key, "h": h, "error": repr(exc)}
                    rows.append(row)
                    print(row, flush=True)
                    save(OUTPUT / f"{g}.json", rows)
    check(not any("error" in r for g in groups for r in read(OUTPUT / f"{g}.json")), "parity failure")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    args = p.parse_args()
    audit(args.groups or list(REF))
