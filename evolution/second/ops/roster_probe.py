"""Cross-mode simulation checks on TRAIN only. Excluded from optimization and benchmarking."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from ..bridge.engine import Pool, Task
from ..design import Inputs, LEADS, encounter, save, check, digest

ORDER = ("previous", "pilot")
SEED = 30_870_000_000


def sample(pool, item):
    key, data, base, head, explicit, i, cid, row, index = item
    try:
        slot = (4, 2, 3, 1, 4, 3, 0)[i % 7] + i // 7 * 5
        s = encounter(key, cid, slot, 339, duration=90, flow=i % 3 == 0)
        scene = Task(
            data.meta[key]["group"], data.folders["train"] / row["profile"], s.n, s.seconds,
            SEED + 16 * index, 1, mode="off", natural=True, lag_ms=s.lag,
            lust=s.lust, waves=s.waves, potion=s.potion, width=len(data.schemas[key]["features"]),
        )
        actor = replace(scene, mode="pure", actor=base / "v1.rly", head=head,
                        static=scene.profile.with_suffix(".f32"),
                        temperature=1.15 if i % 2 else 0.0, takeover=30 if i % 5 == 0 else 0)
        # One worker per kit. Keep only the small summary past the comparison.
        native = pool.call(scene)
        demo = pool.call(replace(scene, mode="teacher", record="learn"))
        check(np.array_equal(native.score, demo.score), "teacher altered simulation")
        regular = pool.call(actor)
        pure = pool.call(replace(actor, record="learn"))
        dagger = pool.call(replace(actor, record="dagger"))
        check(np.array_equal(regular.score, pure.score), "trace recording changed score")
        check(np.array_equal(pure.score, dagger.score), "query changed score")
        check(regular.decisions == dagger.decisions == pure.decisions, "query changed count")
        for field in pure.steps.dtype.names:
            if field not in ("label", "label_cast"):
                check(np.array_equal(pure.steps[field], dagger.steps[field]), "query changed " + field)
        for other in (regular, dagger):
            check(np.array_equal(pure.mechanism, other.mechanism), "mechanism accounting changed")
        summary = Counter(profiles=1, fights=5, waves=int(bool(s.waves)), takeovers=int(bool(actor.takeover)))
        for label, r in (("demo", demo), ("policy", pure)):
            t = r.steps
            summary[label + "_actions"] = len(t)
            switched = explicit[t["a"]]
            summary[label + "_explicit"] = int(switched.sum())
            summary[label + "_secondary"] = int(
                ((t["cast"] >= 0) & (t["current"] >= 0)
                 & (t["cast"] != t["current"]) & ~switched).sum())
        return summary, None
    except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
        return Counter(), [key, cid, index, type(exc).__name__, str(exc)[:200]]


def exercise(panel, engines, output, *, models=None, workers=1, start=0, stop=None,
             keep_going=False, resume=False):
    data = Inputs(panel, output.parent, engines)
    check(not data.dry and "lineage" in data.plan and data.phase == "train", "need staged panel")
    result = {"protocol": data.fingerprint, "engines": data.plan["engines"], "summary": {},
              "failures": [], "start": start, "end": stop, "elapsed": 0.0}
    if resume and output.exists():
        from ..design import read
        previous = read(output)
        check(all(result[k] == previous[k] for k in ("protocol", "engines", "start", "end")),
              "incompatible prior mode check")
        if not previous["failures"]:
            result = previous
    tick = time.monotonic()
    elapsed = result["elapsed"]
    offset = 0
    with Pool(engines, workers) as pool:
        for key in sorted(data.keys, key=lambda k: (k not in LEADS, k)):
            base = panel / "bases" / key
            pilot = models / key / "bc.head" if models else None
            fresh = pilot is not None and pilot.is_file()
            head = pilot if fresh else base / "previous.head"
            mask = np.array([n.startswith("target_") for n in data.schemas[key]["actions"]])
            rows = data.rows["train"][key]
            jobs = [(key, data, base, head, mask, i, cid, row, offset+i)
                    for i, (cid, row) in enumerate(rows.items())
                    if offset + i >= start and (stop is None or offset + i < stop)]
            offset += len(rows)
            if not jobs:
                continue
            if key in result["summary"]:
                check(result["summary"][key]["head"] == digest(head)
                      and result["summary"][key]["profiles"] == len(jobs), "changed probe")
                continue
            summary = Counter()
            for counts, error in pool.executor.map(lambda job: sample(pool, job), jobs):
                if error:
                    print("PROBE_FAILED", *error, flush=True)
                    result["failures"].append(error)
                    save(output, result)
                    check(keep_going and len(result["failures"]) < 100, "failed cross-mode check")
                summary.update(counts)
            result["summary"][key] = dict(summary, head=digest(head), source=ORDER[int(fresh)])
            result["checked"] = sum(v.get("profiles", 0) for v in result["summary"].values())
            result["elapsed"] = elapsed + time.monotonic() - tick
            save(output, result)
            print("PROBE", key, result["checked"], summary["demo_secondary"], summary["policy_secondary"],
                  flush=True)
    check(offset == sum(data.plan["train_size"].values()), "missed kits")
    check(not result["failures"], "errors during probes")
    check(result.get("checked") == min(offset, stop or offset) - start, "incomplete probe")
    result["complete"] = start == 0 and (stop is None or stop >= offset)
    save(output, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", type=Path)
    ap.add_argument("engines", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int)
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--resume", action="store_true")
    exercise(**vars(ap.parse_args()))
