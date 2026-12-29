"""Only training profiles, only smoke seeds, one worker. Discard outcomes and traces."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from ..bridge.engine import (
    DEST,
    SMOKE_HI,
    SMOKE_LO,
    Pool,
    Task,
    check,
    digest,
    read,
    save,
)
from ..sampling.features import encode
from .columns import describe, read_prior, rounded, scales, x_family, z_schema
from .tests import check_history, horizons, support

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "out/v2/sampling/pack"
PANEL = ROOT / "out/arena/panel"
OUT = ROOT / "out/v2/audit"
# index, targets, seconds, lust, lag, waves. Never read the other two partitions.
SCENES = (
    (0, 1, 90, -1, 50, ()),
    (1, 3, 117, 0, 30, ()),
    (16, 5, 132, 36, 80, ()),
    (33, 1, 150, -1, 65, ((25, 25, 3), (87, 32, 7))),
    (46, 8, 168, 52, 45, ()),
)
SEED = 30_893_020_000


def static_checks(out, train, schema):
    all_values = []
    names = schema["features"]
    groups = [None] * len(names)
    for name, (a, b) in schema["groups"].items():
        groups[a:b] = [name] * (b - a)
    check(all(groups) and len(names) == 656, "static schema")
    indices = sorted({i for i, *_ in SCENES})
    baseline = {}
    for key, rows in train["specs"].items():
        check(len(rows) == 48, "train panel")
        for row in rows:
            vector, contract = encode(key, row)
            check(
                row["static"] == vector
                and contract["features"] == names
                and row["id"].startswith("train_"),
                "static reconstruction",
            )
        v = np.array([row["static"] for row in rows], dtype="<f4")
        check(np.all((v >= 0) & (v <= 1)) and len(np.unique(v, axis=0)) == 48, "static uniqueness")
        all_values.append(v)
        section = describe(names, v, families=groups)
        check(len(np.unique(v[indices], axis=0)) == len(indices), "sample duplicates")
        section["sample_varied"] = int(np.sum(np.ptp(v[indices], axis=0) > 0))
        prior = read_prior(PANEL / key, read(PANEL / key / "schema.json"))
        baseline[key] = {
            "inv_zero": None if prior is None else int(np.sum(prior[-1] == 0)),
            "varied": section["summary"]["varied"],
            "sample_varied": section["sample_varied"],
        }
        save(out / "static" / (key + ".json"), section)
    joint = describe(names, np.concatenate(all_values), families=groups)
    joint.update(profiles=sum(map(len, all_values)), specs=baseline)
    save(out / "static.json", joint)
    print("character panel", joint["profiles"], joint["summary"], flush=True)


def one(pool, key, number, meta, rows):
    from ..learner.model import Z_SCALE

    folder = PANEL / key
    schema = read(folder / "schema.json")
    names = schema["features"]
    group = meta["group"]
    x_all = []
    z_all = []
    ids = []
    masks = []
    jobs = []
    for k, (index, targets, seconds, lust, lag, waves) in enumerate(SCENES):
        row = rows[index]
        path = PACK / "train" / row["profile"]
        check(path.parent.name == key and digest(path) == row["profile_sha256"], "profile")
        base = SEED + number * 100 + k * 10
        check(SMOKE_LO < base < SMOKE_HI - 1, "smoke window")
        task = Task(
            group,
            path,
            targets,
            seconds,
            base,
            1,
            mode="teacher",
            record="full_learn",
            width=len(names),
            waves=waves,
            lust=lust,
            lag_ms=lag,
        )
        trace = pool.call(task).steps
        check(len(trace) > 0 and np.all(np.diff(trace["x"][:, 0]) >= 0), "empty or non-monotone trace")
        decisions = check_history(trace)
        x_all.append(trace["x"].copy())
        z_all.append(trace["z"].copy())
        masks.append(trace["mask"].copy())
        ids.append(np.full(len(trace), k, dtype=np.int16))
        jobs.append(
            {
                "profile": row["id"],
                "profile_sha256": row["profile_sha256"],
                "hero": row["hero"],
                "seconds": seconds,
                "targets": targets,
                "lust": lust,
                "lag_ms": lag,
                "waves": waves,
                "seed": base + 1,
                "rows": len(trace),
                "choices": decisions,
            }
        )
        del trace
    sequence = np.concatenate(ids)
    x = np.concatenate(x_all)
    z = np.concatenate(z_all)
    mask = np.concatenate(masks)
    choices = (mask & (mask - 1)) != 0
    check(choices.any(), "no non-forced steps")
    duration = np.array([r["seconds"] for r in jobs], dtype="f4")[sequence]
    aliases = {}
    base = describe(
        names, x, ids=sequence, policy=choices, families=[x_family(n) for n in names], aliases=aliases
    )
    norm = scales(base, x, read_prior(folder, schema), schema, choices)
    zn, zg = z_schema(key, schema)
    ext = describe(
        zn,
        z,
        ids=sequence,
        policy=choices,
        valid=[g != "padding" for g in zg],
        families=zg,
        aliases=aliases,
    )
    clipped = np.abs(z) > 4 * np.array(Z_SCALE, dtype="f4")
    ext["clipping"] = {zn[j]: int(n) for j, n in enumerate(clipped.sum(0)) if n}
    ext["summary"]["clip_rate"] = rounded(clipped.mean())
    leakage = horizons(names, x, z, duration)
    return {
        "spec": key,
        "schema_sha256": digest(folder / "schema.json"),
        "jobs": jobs,
        "rows": len(x),
        "choices": int(choices.sum()),
        "normalization": norm,
        "x": base,
        "z": ext,
        "coverage": support(schema, x, z, mask),
        "future": leakage,
        "checks": {
            "history_matches_past": True,
            "teacher_channels_separate": True,
            "legal_actions": True,
            "finite": True,
        },
    }


def run(out, phase, groups):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    out.mkdir(parents=True, exist_ok=True)
    train = read(PACK / "train/manifest.json")
    roster = read(PACK / "roster.json")["specs"]
    check(train["split"] == "train" and len(train["specs"]) == 27, "require full training panel")
    if phase in ("all", "static"):
        static_checks(out, train, read(PACK / "schema.json"))
    if phase in ("all", "live"):
        from ..learner import model

        engines = {}
        for group in sorted({roster[k]["group"] for k in train["specs"]}):
            if groups and group not in groups:
                continue
            exe = DEST / ("simc-" + group)
            engines[group] = digest(exe)
            check(engines[group] == read(DEST / group / "receipt.json")["binary"], "binary changed")
        settings = {
            "engines": engines,
            "train": digest(PACK / "train/manifest.json"),
            "model": digest(model.__file__),
            "engine_interface": digest(ROOT / "evolution/second/bridge/engine.py"),
            "smoke_seed_base": SEED,
            "record": "full_learn",
            "mode": "teacher",
        }
        with Pool(DEST, 1, workspace=out) as pool:
            for i, (key, rows) in enumerate(sorted(train["specs"].items())):
                if roster[key]["group"] not in engines:
                    continue
                data = one(pool, key, i, roster[key], rows)
                data["engine"] = engines[roster[key]["group"]]
                data["train"] = settings["train"]
                data["scale_model"] = settings["model"]
                save(out / "specs" / (key + ".json"), data)
                print(
                    key,
                    data["rows"],
                    data["choices"],
                    data["x"]["summary"]["dynamic"],
                    data["normalization"].get("inv_zero_varied"),
                    data["future"]["failed"],
                    flush=True,
                )
        check(
            all(digest(DEST / ("simc-" + g)) == v for g, v in engines.items()),
            "bridge changed during audit",
        )
        for group, executable in engines.items():
            save(out / "receipts" / (group + ".json"), {**settings, "engines": {group: executable}})
        if groups:
            return
    if phase != "static":
        from .report import publish

        evidence = {
            g: read(out / "receipts" / (g + ".json"))
            for g in {roster[k]["group"] for k in train["specs"]}
        }
        settings = {
            "engines": {g: r["engines"][g] for g, r in evidence.items()},
            "receipts": evidence,
            "train": digest(PACK / "train/manifest.json"),
        }
        for key in train["specs"]:
            d = read(out / "specs" / (key + ".json"))
            group = roster[key]["group"]
            check(
                d["train"] == settings["train"]
                and d["engine"] == settings["engines"][group]
                and d["scale_model"] == evidence[group]["model"],
                (key, "stale result"),
            )
        save(out / "inputs.json", settings)
        publish(out, sorted(train["specs"]))
        shutil.copyfile(Path(__file__).with_name("README.md"), out / "README.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--phase", choices=["all", "static", "live", "report"], default="all")
    p.add_argument("--groups", nargs="+", choices=("core", "team", "extra", "sub"))
    args = p.parse_args()
    run(args.out, args.phase, args.groups)
