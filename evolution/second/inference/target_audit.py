"""Inspect target selection in the native teacher on TRAIN anchors with new smoke seeds.

Events and masks describe different actions. A native cast aimed at another
enemy is not evidence that a separate retarget operation is worth performing.
No samples from this tool are passed to any optimizer.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..bridge.engine import DEST, Pool, Task, parse
from ..design import check, digest, read, save
from ..simulate import locate

COMPANIONS = (
    "MID2_Rogue_Subtlety.simc",
    "MID2_Warrior_Fury.simc",
    "MID2_Mage_Frost.simc",
    "MID2_Hunter_Beast_Mastery.simc",
)


def audit_events(steps, events, actions):
    counts = Counter()
    names = Counter()
    evidence = []
    marked = "label_cast" in steps.dtype.names
    for ix, (step, event) in enumerate(zip(steps, events, strict=True)):
        primary, actual = int(event["primary_slot"]), int(event["action_slot"])
        mask, action = int(step["mask"]), int(step["a"])
        check(
            int(event["id"]) == action
            and int(event["decision"]) == ix
            and step["id"] == int(event["iteration"]) == 1
            and event["kind"] == "step"
            and abs(float(event["time"]) - float(step["x"][0])) < 1e-3
            and 0 <= action < len(actions)
            and mask & (1 << action),
            "misaligned targeting trace",
        )
        counts["all"] += 1
        if not action:
            continue
        if actions[action].startswith("target_"):
            counts["explicit"] += 1
            if marked:
                destination = int(actions[action].removeprefix("target_")) - 1
                check(
                    int(step["target_mask"][action]) == 1 << destination
                    and int(step["cast"]) == int(step["label_cast"]) == destination,
                    "invalid explicit target switch",
                )
            continue
        if marked:
            # SimC may retain a nominal enemy pointer on a utility action.
            # Only a directed skill has a conditional destination label.
            bits = int(step["target_mask"][action])
            cast = int(step["cast"])
            if not bits:
                check(cast == int(step["label_cast"]) == -1, "spurious destination")
                continue
            check(
                int(step["current"]) == primary - 1
                and cast == int(step["label_cast"]) == actual - 1
                and cast >= 0
                and bits & (1 << cast),
                "teacher disagrees with independent SimC destination",
            )
            counts["direct_labels"] += 1
            counts["multiple_legal"] += int(bits.bit_count() > 1)
        if not (actual and primary):
            continue
        counts["hostile"] += 1
        if primary == actual:
            continue
        name = actions[action]
        aimed = "target_" + str(actual)
        legal = aimed in actions and bool(mask & (1 << actions.index(aimed)))
        counts["secondary"] += 1
        if marked:
            counts["secondary_labels"] += 1
        counts["legal_switch"] += int(legal)
        names[name] += 1
        if len(evidence) < 4:
            evidence.append(
                dict(
                    index=ix,
                    seconds=float(event["time"]),
                    primary=primary,
                    actual=actual,
                    ability=name,
                    slot=action,
                    switch=aimed,
                    legal=legal,
                    cast=actual - 1 if marked else None,
                    legal_destinations=bits.bit_count() if marked else None,
                )
            )
    return dict(
        steps=counts["all"],
        explicit=counts["explicit"],
        hostile=counts["hostile"],
        secondary=counts["secondary"],
        legal_switch=counts["legal_switch"],
        direct_labels=counts["direct_labels"],
        multiple_legal=counts["multiple_legal"],
        secondary_labels=counts["secondary_labels"],
        actions=dict(names),
        examples=evidence,
    )


def collect(task, actions, engine):
    """Use the same static SimC CLI. Event recording is disabled for batch workers."""
    check(
        task.mode == "teacher"
        and task.record == "full_learn"
        and task.count == 1
        and task.base >= 30_820_000_000
        and task.last_seed < 30_830_000_000
        and task.targets == 5
        and task.seconds == 90
        and task.lag_ms == 50
        and task.lust == -1
        and not task.takeover
        and task.natural
        and not task.waves,
        "diagnostic input only",
    )
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        args = [engine]
        for name in ("queue_lag", "gcd_lag", "channel_lag", "default_world_lag"):
            args.extend((name + "=0.050000", name + "_stddev=0"))
        args.append(task.profile)
        if task.group == "team":
            args.extend(task.profile.parent / ally for ally in COMPANIONS)
        args.extend(
            (
                "threads=1",
                "target_error=0",
                "fixed_time=1",
                "vary_combat_length=0",
                "deterministic=0",
                "report_details=1",
                "desired_targets=5",
                "max_time=90",
                "seed=" + str(task.base),
                "iterations=2",
                "override.bloodlust=0",
                "fight_style=Patchwerk",
            )
        )
        options = dict(
            MODE="teacher",
            GENERIC_EVENTS="events.tsv",
            PAIR_LOG="paired.tsv",
            PAIR_BASE=str(task.base),
            FIXED_LAG="1",
            TAKEOVER="0",
            SUMMARY="summary.tsv",
            RECORD="full_learn",
            QUERIES="8",
            MEMORY="1",
            NATURAL="1",
            EXTENDED="1",
        )
        env = dict(PATH=os.defpath, LANG="C", LC_ALL="C", HOME=tmp)
        env.update({"RELAY_" + k: v for k, v in options.items()})
        job = subprocess.run(
            args, env=env, cwd=d, timeout=40, capture_output=True, check=False
        )
        check(
            job.returncode == 0,
            "event diagnostic failed for " + task.profile.parent.name,
        )
        result = parse(d, task, 0, 0)
        with (d / "events.tsv").open() as f:
            events = (r for r in csv.DictReader(f, delimiter="\t") if r["kind"] == "step")
            audit = audit_events(result.steps, events, actions)
        audit["events_sha256"] = digest(d / "events.tsv")
        return result, audit


def verify_targets(root, folder, engines=DEST):
    panel, _run, state = locate(root.resolve())
    plan = read(panel / "protocol.json")
    if engines == DEST and plan["protocol"] < 5:
        engines = DEST.with_name("second-bridge")
    proof = read(root / "verified.json")
    check(proof["valid"] and proof["protocol"] == state["protocol"], "audit required")
    manifest = read(panel / "train/manifest.json")["specs"]
    reports = {}
    totals = Counter()
    engines = engines.resolve()
    with Pool(engines, 1) as pool:
        for index, key in enumerate(sorted(plan["specs"])):
            spec = plan["specs"][key]
            rows = manifest[key]
            actions_by_id = read(panel / "bases" / key / "schema.json")
            actions = actions_by_id["actions"]
            support = proof["exposure"]["specs"][key]["actions"]
            mapped = [q for q in support if q["name"].startswith("target_")]
            info = dict(
                target_slots=len(mapped),
                offered=sum(a["legal"] > 0 for a in mapped),
                positive=sum(a["teacher"] + a["dagger"] for a in mapped),
                actual=sum(a["taken"] for a in mapped),
                examples=[],
            )
            reports[key] = info
            if not mapped:
                continue
            engine = engines / ("simc-" + spec["group"])
            check(digest(engine) == plan["engines"][spec["group"]], "wrong engine")
            for hero, row in enumerate(rows[:2]):
                src = panel / "train" / row["profile"]
                check(
                    row["hero"] == hero
                    and row["kind"] in ("s1", "anchor")
                    and src.parent.name == key
                    and src.suffix == ".simc"
                    and digest(src) == row["profile_sha256"],
                    "train anchor",
                )
                t = Task(
                    spec["group"],
                    src,
                    5,
                    90,
                    30_820_000_000 + index * 50 + hero * 10,
                    1,
                    mode="teacher",
                    record="full_learn",
                    width=len(actions_by_id["features"]),
                    natural=True,
                    lag_ms=50,
                    lust=-1,
                )
                native, teacher = pool.run([replace(t, record="summary", mode="off"), t])
                observed, record = collect(t, actions, engine)
                check(
                    np.array_equal(native.score, teacher.score)
                    and np.array_equal(native.score, observed.score)
                    and np.array_equal(teacher.steps, observed.steps),
                    "events affected the native fight " + key,
                )
                record.update(
                    seed=t.last_seed,
                    hero=spec["heroes"][hero],
                    profile=row["id"],
                    digest=digest(src),
                )
                info["examples"].append(record)
                for field in (
                    "steps",
                    "explicit",
                    "hostile",
                    "secondary",
                    "legal_switch",
                    "direct_labels",
                    "multiple_legal",
                    "secondary_labels",
                ):
                    totals[field] += record[field]
                totals["fixtures"] += 1
            totals["mapped_specs"] += 1
            totals["uses_secondary"] += int(any(q["secondary"] for q in info["examples"]))
    result = dict(
        protocol=state["protocol"],
        dry=plan["dry"],
        totals=dict(totals),
        specs=reports,
        split="train",
        targets=5,
        duration=90,
        lag_ms=50,
        lust=False,
        parity=True,
    )
    save(folder / "target-audit.json", result)
    print("TARGETS", result["totals"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    verify_targets(a.root, a.root / "review")
