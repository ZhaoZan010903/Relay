"""Compare the new queue with the individually invoked archived engines on train fixtures."""

import argparse, dataclasses, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .engine import read, save, digest, check, Pool, Task
from .profiles import DEFAULT_DIR, FROZEN
from .build import REF, DEST, HASHES


def reference(t):
    with tempfile.TemporaryDirectory() as tmp:
        mode = t.mode
        env = dict(
            PATH=os.defpath, LANG="C", LC_ALL="C", RELAY_PAIR_BASE=str(t.base), RELAY_PAIR_LOG="paired.tsv"
        )
        if mode != "off":
            env.update(
                RELAY_MODE=mode,
                RELAY_POLICY=str(t.actor.resolve()),
                RELAY_SEED=str(t.base ^ 0x63EA9),
                RELAY_TEMPERATURE="0",
                RELAY_SUMMARY="summary.tsv",
            )
        extra = []
        if t.group == "team":
            extra = [
                (t.profile.parent / m["profile"]).resolve()
                for m in read(t.profile.with_name("schema.json"))["roster"][1:]
            ]
        p = subprocess.run(
            [
                FROZEN / "bin" / REF[t.group],
                t.profile.resolve(),
                *extra,
                "threads=1",
                "target_error=0",
                "fixed_time=1",
                "vary_combat_length=0",
                "fight_style=Patchwerk",
                "deterministic=0",
                "report_details=1",
                f"desired_targets={t.targets}",
                f"max_time={t.seconds}",
                f"seed={t.base}",
                f"iterations={t.count + 1}",
            ],
            cwd=tmp,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=100,
        )
        check(p.returncode == 0, p.stderr.decode(errors="replace")[-240:])
        return np.loadtxt(Path(tmp) / "paired.tsv", ndmin=2)[:, 4]


def one(pool, root, m, key, h, ix):
    folder = root / key
    width = len(read(folder / "schema.json")["features"])
    start = 30_010_000_000 + ix * 500
    base = Task(m["group"], folder / f"H{h}-base.simc", 3 if h else 1, 90, start, 3, None, "summary", "off")
    native = pool.call(base)
    check(np.array_equal(native.score, reference(base)), key + " reference diverged")
    history = m["initial"]
    result = dict(key=key, h=h, seed=start, count=3, ref=True, actor=False, shams=0)
    if not history:
        demo = pool.call(dataclasses.replace(base, mode="teacher", record="learn", width=width))
        check(
            len(demo.steps) > 0 and np.allclose(demo.score, native.score, rtol=1e-10, atol=1e-6),
            "cold demo parity",
        )
        result["teacher"] = len(demo.steps)
    else:
        pure = dataclasses.replace(base, actor=folder / "initial.rly", mode="pure", width=width)
        control = reference(pure)
        greedy = pool.call(pure)
        check(np.array_equal(control, greedy.score), f"{key} queue disagrees")
        branch = pool.call(dataclasses.replace(pure, record="cf"))
        trace = pool.call(dataclasses.replace(pure, record="learn", temperature=0.72))
        check(
            np.array_equal(control, branch.score) and len(trace.steps) > 0, "branch or exploration failure"
        )
        result.update(actor=True, shams=branch.controls, trace=len(trace.steps))
    print("OK", key, h, result["shams"], flush=True)
    return result


def audit(panel, workers=2):
    cfg = read(panel / "roster.json")["specs"]
    results = []
    for g in set(x["group"] for x in cfg.values()):
        check(
            digest(FROZEN / "bin" / REF[g]) == HASHES[g]
            and digest(DEST / ("simc-" + g)) == read(DEST / g / "receipt.json")["binary"],
            "binary changed",
        )
    with Pool(DEST, workers) as pool, ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [
            (k, h, executor.submit(one, pool, panel, cfg[k], k, h, i * 2 + h))
            for i, k in enumerate(sorted(cfg))
            for h in range(2)
        ]
        for k, h, job in jobs:
            try:
                results.append(job.result())
            except Exception as e:
                print("FAILED", k, h, repr(e), flush=True)
    save(panel / "reference.audit.json", results)
    print("METRICS", len(results), sum(r["shams"] for r in results), sum(r.get("trace", 0) for r in results))
    check(len(results) == 2 * len(cfg), "bridge QA incomplete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, default=DEFAULT_DIR)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    audit(args.panel, args.workers)
