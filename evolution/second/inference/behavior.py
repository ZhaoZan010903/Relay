"""Describe behavior on the weakest non-takeover TRAIN fixture per hero tree.

This is a post-run diagnosis. There is no policy fitting, forced correction or
use of scores from development, the blind matrix, or supplemental replication.
"""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..bridge.engine import DEST, Pool, Task
from ..design import Scene, check, digest, read, save
from ..simulate import load_bundle, locate


def describe(trace, names):
    # Only decisions for which another action was legal are counted as a choice.
    free = trace[(trace["mask"] & (trace["mask"] - np.uint64(1))) != 0]
    stats = Counter(names[a] for a in free["a"])
    secondary = Counter()
    if "cast" in free.dtype.names:
        for row in free:
            name = names[row["a"]]
            if (not name.startswith("target_") and row["cast"] >= 0
                    and row["current"] >= 0 and row["current"] != row["cast"]):
                secondary[name] += 1
    best = (0, 0, 0, 0)
    run = 0
    for ix, a in enumerate(free["a"]):
        if a != 0:
            run = 0
            continue
        run += 1
        start = ix - run + 1
        t0 = float(free["z"][start][0])
        t1 = float(free["z"][ix][0])
        if (run, t1 - t0) > best[:2]:
            best = (run, t1 - t0, t0, ix)
    n, elapsed, t0, end = best
    simultaneous = alternatives = []
    if n > 0:
        masks = free["mask"][end - n + 1 : end + 1]
        common = int(np.bitwise_and.reduce(masks))
        any_available = int(np.bitwise_or.reduce(masks))
        simultaneous = [name for j, name in enumerate(names) if j and common & (1 << j)]
        alternatives = [name for j, name in enumerate(names) if j and any_available & (1 << j)]
    return dict(
        decisions=len(free),
        forced=len(trace) - len(free),
        wait=stats[names[0]],
        max_run=n,
        elapsed=elapsed,
        start=t0,
        common=simultaneous,
        options=alternatives,
        moves=sum(v for k, v in stats.items() if k != names[0] and not k.startswith("target_")),
        explicit_switches=sum(v for k, v in stats.items() if k.startswith("target_")),
        secondary_casts=dict(secondary),
        total=len(trace),
        counts=dict(stats),
    )


def analyze(root, dest, workers=2, engines=DEST):
    panel, run, state = locate(root)
    plan = read(panel / "protocol.json")
    if engines == DEST and plan["protocol"] < 5:
        engines = DEST.with_name("second-bridge")
    proof = read(root / "verified.json")
    check(proof["valid"] and proof["protocol"] == state["protocol"], "audit required")
    training = read(panel / "train/manifest.json")["specs"]
    bundle = read(run / "test.lock.json")["models"]
    for group in set(v["group"] for v in plan["specs"].values()):
        check(digest(engines / ("simc-" + group)) == plan["engines"][group], "engine mismatch")
    results = {}
    with tempfile.TemporaryDirectory() as tmp, Pool(engines, workers) as pool:
        directory = Path(tmp)
        for k, meta in sorted(plan["specs"].items()):
            specs = read(panel / "bases" / k / "schema.json")
            ledger = state["specs"][k]
            bank = ledger["scout"]
            offered = {t["id"]: t for t in training[k] if t["id"] in bank}
            scenes = {x["scene"]["cid"]: Scene.load(x["scene"]) for x in plan["scenarios"]["train"][k]}
            models = bundle[k]
            actor = run / "actors" / (k + ".relay")
            width = load_bundle(
                actor,
                directory,
                protocol=state["protocol"],
                key=k,
                tag=meta["version"],
                base_digest=models["v1.rly"],
                head_digest=models["v2.head"],
            )
            details = []
            # Scout arrays are ordered by planned scenario, not by insertion
            # order in a JSON document.
            file = run / "training" / ("scout-" + k + ".npz")
            check(digest(file) == ledger["scout_sha"], "scout comparison")
            with np.load(file, allow_pickle=False) as archive:
                seq = list(map(str, archive["configs"]))
                relative = {}
                for j, name in enumerate(seq):
                    native, prior = archive[f"p{j}"]
                    relative[name] = float(prior.mean() / native.mean() - 1)
                for hero in (0, 1):
                    valid = [a for a in seq if offered[a]["hero"] == hero and not scenes[a].takeover]
                    if not valid:
                        continue
                    cid = min(valid, key=lambda c: (relative[c], c))
                    scene = scenes[cid]
                    f = panel / "train" / offered[cid]["profile"]
                    check(digest(f) == offered[cid]["profile_sha256"], "training fixture")
                    t = Task(
                        meta["group"],
                        f,
                        scene.n,
                        scene.seconds,
                        bank[cid]["seed"],
                        1,
                        mode="off",
                        width=width,
                        natural=True,
                        lag_ms=scene.lag,
                        lust=scene.lust,
                        potion=scene.potion,
                        waves=scene.waves,
                    )
                    teach = replace(t, mode="teacher", record="full_learn")
                    control = replace(t, mode="pure", actor=directory / "v1.rly", record="full_learn")
                    proposed = replace(control, head=directory / "v2.head", static=f.with_suffix(".f32"))
                    ref, a, b, c = pool.run((t, teach, control, proposed))
                    previous = archive["p" + str(seq.index(cid))]
                    checks = dict(
                        native=bool(ref.score[0] == previous[0, 0]),
                        teacher=bool(a.score[0] == ref.score[0]),
                        prior=bool(b.score[0] == previous[1, 0]),
                    )
                    traces = {
                        name: describe(r.steps, specs["actions"])
                        for name, r in (("teacher", a), ("v1", b), ("v2", c))
                    }
                    details.append(
                        dict(
                            profile=cid,
                            hero=meta["heroes"][hero],
                            checks=checks,
                            seed=t.base + 1,
                            seconds=t.seconds,
                            targets=t.targets,
                            waves=len(t.waves),
                            actor=digest(actor),
                            **traces,
                        )
                    )
            check(details, "no suitable training fixture " + k)
            results[k] = details
        counts = dict(pool.stats)
    allrows = [u for rows in results.values() for u in rows]
    out = dict(
        policy="weakest earlier TRAIN scout for each hero, standard start, one seed, no tuning",
        protocol=state["protocol"],
        dry=plan["dry"],
        trials=len(allrows),
        matched={a: sum(r["checks"][a] for r in allrows) for a in ("native", "teacher", "prior")},
        stats=counts,
        records=results,
    )
    save(dest / "behavior.json", out)
    worst = sorted(
        (
            (v["v2"]["elapsed"], k, v["profile"], v["v2"]["max_run"])
            for k, row in results.items()
            for v in row
        ),
        reverse=True,
    )[:4]
    print(out["trials"], out["matched"], worst)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    analyze(a.root, a.root / "review", a.workers)
