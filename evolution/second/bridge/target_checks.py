"""Paired, offline diagnostics on TRAIN anchors and fresh smoke seeds only.

The artificial heads below force a direct cast or an explicit switch to make
execution observable. They cannot enter training, validation or model selection.
"""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .build import BASE, ROOT
from .engine import DEST, Pool, Task, check, digest, legacy_dtype, read, save
from .parity import OUTPUT, identical, same

CAMPAIGN = ROOT / "out/v2/campaign01"
PREVIOUS = BASE / "second-bridge"
WAVES = ((12, 18, 7), (46, 23, 4))
DOT_PROBES = {
    "druid_balance": "moonfire",
    "druid_feral": "rake",
    "rogue_assassination": "garrote",
    "warlock_affliction": "agony",
    "priest_shadow": "shadow_word_pain",
}


def paired(tasks, previous, pool):
    old, new = previous.run(tasks), pool.run(tasks)
    for t, earlier, current in zip(tasks, old, new, strict=True):
        check(earlier.steps.dtype == legacy_dtype(t.width), "old engine trace ABI")
        check(
            identical(earlier, current, earlier.steps.dtype.names),
            f"old actor or residual changed {t.profile.parent.name} {t.head}",
        )
    return sum(len(r.steps) for r in new)


def secondary_counts(steps, actions, expert=False):
    a, cast = ("label", "label_cast") if expert else ("a", "cast")
    chosen = steps[a][(steps[cast] >= 0) & (steps[cast] != steps["current"])]
    return Counter(actions[i] for i in chosen if not actions[i].startswith("target_"))


def verify_entities(steps):
    # There is one resident and two non-overlapping cohorts. Enemy IDs for
    # recurring slots must be new even if SimC reuses the same pointer.
    check(np.all(steps["entity"][:, 0] == 0), "resident changed")
    present = (steps["entity"] >= 0).sum(1)
    check(np.array_equal(present, steps["z"][:, 5]), "enemy count")
    cohorts = []
    for start, length, adds in WAVES:
        tick = steps["x"][:, 0]
        inside = (tick > start + 0.01) & (tick < start + length - 0.01)
        seen = steps["entity"][inside, 1 : adds + 1]
        check(len(seen) > 0 and np.all(seen == seen[0]) and np.all(seen > 0), "unstable wave")
        cohorts.append(set(seen[0]))
        check(np.all(present[inside] == adds + 1), "missing active enemy")
    check(cohorts[0].isdisjoint(cohorts[1]), "reused incarnation")
    check(np.all(present[steps["x"][:, 0] > 70] == 1), "despawned add still offered")


def verify_mechanisms(result):
    for metrics, extra in zip(result.metrics, result.mechanism, strict=True):
        s = result.steps[result.steps["id"] == metrics["id"]]
        free = s[(s["mask"] & (s["mask"] - 1)) != 0]
        counters = extra["counters"]
        slots = s["m"][:, :80].reshape(-1, 8, 10)
        check(
            len(free) == counters[0] == metrics["actions"] + metrics["waits"] - metrics["forced"]
            and np.count_nonzero(free["entity"] >= 0) == counters[1]
            and 8 * free["m"][:, 81].sum() == counters[2]
            and counters[3] >= counters[4]
            and np.array_equal(slots[:, :, 0], s["current"][:, None] == np.arange(8))
            and np.allclose(slots[:, :, 1] * 10, np.rint(slots[:, :, 1] * 10))
            and not np.any(slots[:, :, 1][slots[:, :, 2] == 1])
            and not np.any(slots[s["entity"] == -1]),
            "mechanism counters or target features diverged",
        )


def joint_error(steps, temperature):
    rows = np.arange(len(steps))

    def logp(scores, bits, selected):
        slots = np.arange(scores.shape[1], dtype="u8")
        legal = (bits.astype("u8")[:, None] >> slots) & 1
        scaled = np.where(legal, scores.astype("f8") / temperature, -np.inf)
        return scaled[rows, selected] - np.logaddexp.reduce(scaled, axis=1)

    expected = logp(steps["target"], steps["mask"], steps["a"])
    offered = steps["target_mask"][rows, steps["a"]]
    # Give nontargeted decisions a trivial, unit-mass distribution.
    extra = logp(steps["target_scores"], np.maximum(offered, 1), np.maximum(steps["cast"], 0))
    error = float(np.max(np.abs(steps["lp"] - expected - extra)))
    check(error < 2e-5, f"invalid joint behavior probability {error}")
    return error


def probe(pool, task, schema, folder, key):
    import torch

    from ..learner.model import Residual

    names = schema["actions"]
    mark = DOT_PROBES[key]
    idx = names.index(mark)
    head = folder / f"{key}.head"
    model = Residual.load(task.head.read_bytes())
    with torch.no_grad():
        model.output.bias[idx] += 128
        # Increase the logit for every secondary relative to the primary.
        model.target_skill[idx, 0] = -0.6
        active = torch.zeros_like(model.target_seen)
        active[idx] = 1
        model.set_target_gate(active)
    head.write_bytes(model.dump())
    test = replace(task, head=head, temperature=0, targets=1, waves=WAVES)
    greedy = pool.call(test)
    verify_entities(greedy.steps)
    s = greedy.steps
    hits = (s["a"] == idx) & (s["cast"] >= 0) & (s["cast"] != s["current"])
    check(np.any(hits), "probe never cast directly " + key)
    stable = hits[:-1] & (s["entity"][:-1] == s["entity"][1:]).all(1)
    check(np.all(s["current"][:-1][stable] == s["current"][1:][stable]), "primary changed " + key)
    check(np.any(stable), "no stable target example")
    observed = 0
    for i in np.flatnonzero(stable):
        t = int(s["cast"][i]) + 1
        columns = [
            j
            for j, f in enumerate(schema["features"])
            if f in (f"target_{t}_dot_{mark}_remains", f"target_{t}_dot_{mark}_dmg_remains")
        ]
        if columns and s["x"][i + 1, columns].max() > s["x"][i, columns].max():
            observed += 1
    check(observed > 0, "no direct DoT on the chosen enemy " + key)
    temp = 0.91
    rollout = replace(test, temperature=temp)
    normal, labelled, summary = pool.run(
        [rollout, replace(rollout, record="dagger"), replace(rollout, record="summary")]
    )
    keys = set(normal.steps.dtype.names) - {"label", "label_cast"}
    check(identical(normal, labelled, keys) and same(normal, summary), "probe changed by supervision")
    check(np.array_equal(normal.mechanism, labelled.mechanism), "expert changed counters")
    verify_entities(normal.steps)
    error = joint_error(normal.steps, temp)
    sampled = normal.steps[normal.steps["a"] == idx]
    sampled = sampled[sampled["target_mask"][:, idx] > 1]
    check(np.any(sampled["cast"] >= 2), "no stochastic secondary choices")
    result = {
        "mark": mark,
        "direct_casts": int(hits.sum()),
        "followup_dot_increases": observed,
        "sampled_direct": sum(secondary_counts(normal.steps, names).values()),
        "max_joint_logp_error": error,
        "seed": test.last_seed,
        "dagger_isolated": True,
    }
    if key == "warlock_affliction":
        # Same first wave and fight length. Change only an unrevealed second wave.
        later = pool.call(replace(test, waves=(WAVES[0], (72, 12, 2))))
        first = s[s["x"][:, 0] < 45]
        second = later.steps[later.steps["x"][:, 0] < 45]
        check(len(first) and np.array_equal(first, second), "future wave changed policy-visible history")
        result["unchanged_prefix_steps"] = len(first)
        with torch.no_grad():
            model.output.bias[names.index("target_2")] += 256
        head.write_bytes(model.dump())
        switched = pool.call(test)
        s = switched.steps
        switches = np.flatnonzero(s["a"] == names.index("target_2"))
        check(len(switches) >= 2 and np.all(s["cast"][switches] == 1), "explicit switch not taken")
        check(np.all(s["current"][switches + 1] == 1), "explicit switch ignored")
        check(np.all(s["current"][s["z"][:, 5] == 1] == 0), "lost resident after switch")
        result["explicit_switches"] = len(switches)
    return result


def one(previous, pool, panel, spec, key, index, hero, tmp):
    source = panel / "train" / key / f"train_{hero:03d}.simc"
    schema = read(panel / "bases" / key / "schema.json")
    model = CAMPAIGN / "archive/run/models" / key
    t = Task(
        spec["group"],
        source,
        1 if hero else 5,
        90,
        30_855_000_000 + index * 1000 + hero * 100,
        1,
        model / "v1.rly",
        "learn",
        "pure",
        temperature=0.91,
        width=len(schema["features"]),
        head=model / "v2.head",
        static=source.with_suffix(".f32"),
        natural=True,
        waves=WAVES if hero else (),
        lag_ms=50,
        lust=-1,
        queries=12,
    )
    actions = schema["actions"]
    off = replace(t, actor=None, head=None, static=None, mode="off", temperature=0, record="summary")
    teacher = replace(off, mode="teacher", record="full_learn")
    native, bc = pool.run([off, teacher])
    check(same(native, bc), "native mismatch " + key)
    verify_mechanisms(bc)
    if hero:
        verify_entities(bc.steps)
    trained = replace(t, temperature=0)
    legacy_steps = paired([replace(t, head=None, static=None), trained], previous, pool)
    plain, forked = pool.run([t, replace(t, record="dagger")])
    verify_mechanisms(plain)
    keys = set(plain.steps.dtype.names) - {"label", "label_cast"}
    check(identical(plain, forked, keys), "DAgger changed trajectory " + key)
    check(np.array_equal(plain.mechanism, forked.mechanism), "DAgger changed counters " + key)
    evidence = {
        "key": key,
        "hero": hero,
        "seed": t.last_seed,
        "group": t.group,
        "profile": digest(source),
        "teacher_steps": len(bc.steps),
        "teacher_direct": dict(secondary_counts(bc.steps, actions)),
        "queries": int(forked.metrics["queries"][0]),
        "labels": int(forked.metrics["labels"][0]),
        "dagger_direct": dict(secondary_counts(forked.steps, actions, True)),
        "legacy_steps": legacy_steps,
        "native_dps": float(native.score[0]),
        "teacher_equal": True,
        "legacy_equal": True,
        "dagger_isolated": True,
    }
    if not hero and t.group != "sub":
        # The archived generic event stream logs SimC's actual action pointer
        # and its target, independently of the new binary columns. This uses
        # a fresh part of the event audit's reserved diagnostic seed interval.
        from ..inference.target_audit import collect

        event_task = replace(teacher, base=30_829_700_000 + index * 50)
        original, audit = collect(event_task, actions, PREVIOUS / ("simc-" + t.group))
        current = pool.call(event_task)
        check(same(original, current), "observer changed archived fight " + key)
        direct = secondary_counts(current.steps, actions, True)
        check(direct == audit["actions"], "native target labels changed " + key)
        evidence["native_events"] = {
            "seed": event_task.last_seed,
            "sha256": audit["events_sha256"],
            "direct": audit["secondary"],
        }
    if hero and key in DOT_PROBES:
        evidence["probe"] = probe(pool, replace(t, base=t.base + 20), schema, tmp, key)
    return evidence


def run(keys=()):
    panel = CAMPAIGN / "panel"
    plan = read(panel / "protocol.json")
    specs = plan["specs"]
    previous = plan["engines"]
    chosen = set(keys) if keys else set(specs)
    check(chosen and chosen <= specs.keys(), "unknown spec")
    groups = sorted({specs[k]["group"] for k in chosen})
    binaries = {g: digest(DEST / ("simc-" + g)) for g in groups}
    for g in groups:
        check(digest(PREVIOUS / ("simc-" + g)) == previous[g], "legacy engine changed")
    details = []
    with tempfile.TemporaryDirectory(dir=DEST) as tmp, Pool(PREVIOUS, 1) as old, Pool(DEST, 1) as new:
        for i, key in enumerate(sorted(specs)):
            if key not in chosen:
                continue
            for hero in (0, 1):
                row = one(old, new, panel, specs[key], key, i, hero, Path(tmp))
                print(
                    key, hero, row["teacher_direct"], row["dagger_direct"], row.get("probe"), flush=True
                )
                details.append(row)
    totals = {
        name: sum(row[name] for row in details)
        for name in ("teacher_steps", "queries", "labels", "legacy_steps")
    }
    for kind in ("teacher_direct", "dagger_direct"):
        totals[kind] = sum(sum(row[kind].values()) for row in details)
    totals["probes"] = sum("probe" in r for r in details)
    totals["native_event_direct"] = sum(r.get("native_events", {}).get("direct", 0) for r in details)
    totals["fixtures"] = len(details)
    totals["specs"] = len(chosen)
    report = {
        "split": "train",
        "waves": WAVES,
        "current": binaries,
        "previous": previous,
        "totals": totals,
        "details": details,
    }
    if not keys:
        check(totals["teacher_direct"] and totals["dagger_direct"], "missing directed supervision")
        check(totals["probes"] == len(DOT_PROBES), "missing execution probe")
        save(OUTPUT / "targets.json", report)
    print("TARGETS", totals, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="*")
    run(parser.parse_args().keys)
