"""Closed-model functional replay on training inputs only. Never used to select a checkpoint."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..bridge.engine import DEST, Pool, Task
from ..design import Scene, check, digest, read, save
from ..simulate import compare, load_bundle, locate


def opener(x, dictionary):
    s = x[x["id"] == 1]
    valid = s[(s["mask"] & (s["mask"] - np.uint64(1))) != 0]
    a = s[s["a"] != 0]
    return dict(
        steps=len(s),
        choices=len(valid),
        voluntary_waits=int(np.count_nonzero(valid["a"] == 0)),
        first_free=dictionary[valid[0]["a"]] if len(valid) else None,
        non_wait=[dict(action=dictionary[r["a"]], time=round(float(r["x"][0]), 3),
                       cast=int(r["cast"]) if "cast" in a.dtype.names else -1,
                       current=int(r["current"]) if "current" in a.dtype.names else -1)
                  for r in a[:10]],
        first=dictionary[a[0]["a"]] if len(a) else None,
        first_time=float(a[0]["x"][0]) if len(a) else None,
        actions=dict(Counter(dictionary[i] for i in a["a"])),
    )


def openers(pool, root, engines, panel, run, state, plan):
    models = read(run / "test.lock.json")["models"]
    results = read(run / "results.json")["specs"]
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for k, meta in sorted(plan["specs"].items()):
            st = state["specs"][k]
            actor = run / "actors" / (k + ".relay")
            check(digest(actor) == results[k]["model"]["sha"], "actor digest")
            width = load_bundle(
                actor,
                directory,
                protocol=state["protocol"],
                key=k,
                tag=meta["version"],
                base_digest=models[k]["v1.rly"],
                head_digest=models[k]["v2.head"],
            )
            schema = read(panel / "bases" / k / "schema.json")
            group = meta["group"]
            records = []
            for j, trial in enumerate(st["s1"]["reference"]):
                path = run / "s1" / k / (str(j) + ".npz")
                check(digest(path) == trial["sha"], "teacher evidence")
                a = Scene.load(trial["scene"])
                check(
                    a.spec == k and a.takeover == 0 and not a.waves and a.lust < 0, "expected fixed S1"
                )
                f = panel / "train" / k / (a.cid + ".simc")
                clock = Task(
                    group,
                    f,
                    a.n,
                    a.seconds,
                    trial["seed"],
                    1,
                    mode="off",
                    natural=True,
                    width=width,
                    lag_ms=a.lag,
                    lust=a.lust,
                    potion=a.potion,
                )
                control = replace(clock, mode="pure", actor=directory / "v1.rly", record="full_learn")
                proposed = replace(control, head=directory / "v2.head", static=f.with_suffix(".f32"))
                native, prior, policy = pool.run([clock, control, proposed])
                with np.load(path, allow_pickle=False) as z:
                    original = z["trajectory"]
                    delta = float(native.score[0] - z["native"][0])
                arms = {
                    name: opener(x, schema["actions"])
                    for name, x in (("teacher", original), ("v1", prior.steps), ("v2", policy.steps))
                }
                records.append(
                    dict(
                        targets=a.n,
                        seconds=a.seconds,
                        seed=trial["seed"] + 1,
                        delta=delta,
                        native_match=delta == 0.0,
                        **arms,
                    )
                )
            rows[k] = records
            print(k, len(records), "openings", flush=True)
    return rows


def run_profiles(root, folder, engines=DEST, workers=2):
    panel, run, state = locate(root)
    plan = read(panel / "protocol.json")
    if engines == DEST and plan["protocol"] < 5:
        engines = DEST.with_name("second-bridge")
    prof = read(panel / "train/manifest.json")["specs"]
    verify = read(root / "verified.json")
    check(verify["valid"] and verify["protocol"] == state["protocol"], "audit required")
    for g in set(v["group"] for v in plan["specs"].values()):
        check(digest(engines / ("simc-" + g)) == plan["engines"][g], "engine mismatch")
    folder.mkdir(exist_ok=True, parents=True)
    with Pool(engines, workers) as pool:
        rows = openers(pool, root, engines, panel, run, state, plan)
        stats = dict(pool.stats)
    takeovers = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for j, k in enumerate(sorted(rows)):
            r = prof[k][-1]
            src = panel / "train" / r["profile"]
            check(
                r["id"] in state["specs"][k]["scout"] and digest(src) == r["profile_sha256"],
                "only trained configurations allowed for replay",
            )
            d, example = compare(
                root,
                src,
                Path(tmp) / k,
                engines,
                n=3,
                targets=2,
                seconds=90,
                waves=((24, 22, 3), (57, 14, 1)),
                seed=181_400_000_001 + j * 100,
                lag=50,
                lust=44,
                potion=False,
                takeover=27,
                workers=workers,
                fixed_team=k == "evoker_augmentation",
            )
            check(
                example["spec"] == k
                and example["talents"] == r["talent_sha256"]
                and example["gear"] == r["gear_sha256"]
                and example["static"] == digest(src.with_suffix(".f32")),
                "fixture changed",
            )
            with np.load(d / "pairs.npz", allow_pickle=False) as z:
                m = z["metrics"]
                check(
                    np.all(m["takeover_time"] >= 27)
                    and np.all(m["prefix_calls"] > 0)
                    and np.all(m["prefix_damage"] > 0)
                    and np.all(m["inference_count"] > 0),
                    "takeover replay failed",
                )
                takeovers[k] = dict(
                    profile=r["id"],
                    first_seed=example["first_seed"],
                    pairs=example["pairs"],
                    prefix_equal=True,
                    policy=example["policy"],
                    min_calls=int(m["prefix_calls"].min()),
                    decision_count=int(m["inference_count"].sum()),
                    min_time=float(m["takeover_time"].min()),
                    max_time=float(m["takeover_time"].max()),
                    metric=example["metric"],
                    dynamic_waves=2,
                    potion=False,
                    lust=44,
                )
            print(k, "prefix matched", flush=True)
    full = [f for rec in rows.values() for f in rec]
    proof = dict(
        provenance="Closed-model functional checks on TRAIN inputs; excluded from scored run and tuning",
        protocol=state["protocol"],
        dry=plan["dry"],
        openings=rows,
        takeovers=takeovers,
        opening_counts=stats,
        trials=len(full),
        pairs=sum(v["pairs"] for v in takeovers.values()),
        exact=sum(t["native_match"] for t in full),
        matching_openers=sum(t["teacher"]["first"] == t["v2"]["first"] for t in full),
    )
    save(folder / "postflight.json", proof)
    print(
        len(rows),
        "models",
        len(full),
        "S1 openings",
        proof["exact"],
        "exact native replays",
        proof["pairs"],
        "prefix checks",
    )
    return proof


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--engines", type=Path, default=DEST)
    cli.add_argument("--workers", type=int, default=2)
    a = cli.parse_args()
    run_profiles(a.root, a.out or a.root / "review", a.engines, a.workers)
