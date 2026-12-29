"""Regression for the Devourer train_017 trace allocation failure, train data only."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..design import encounter
from .build import ROOT
from .engine import DEST, Pool, Task, check, digest, read, save
from .parity import OUTPUT, identical, same
from .target_checks import PREVIOUS

KEY = "demon_hunter_devourer"
AFFECTED = 17
SEED = 30_870_000_000 + 16 * (593 - AFFECTED)


def task(panel, i):
    base = panel / "bases" / KEY
    cid = f"train_{i:03d}"
    src = panel / "train" / KEY / (cid + ".simc")
    index = (4, 2, 3, 1, 4, 3, 0)[i % 7]
    s = encounter(KEY, cid, index + i // 7 * 5, 339, duration=90, flow=i % 3 == 0)
    return Task(
        "core",
        src,
        s.n,
        s.seconds,
        SEED + 16 * i,
        1,
        actor=base / "v1.rly",
        head=base / "previous.head",
        static=src.with_suffix(".f32"),
        width=len(read(base / "schema.json")["features"]),
        temperature=1.15 if i % 2 else 0.0,
        takeover=30 if i % 5 == 0 else 0,
        natural=True,
        lag_ms=s.lag,
        lust=s.lust,
        waves=s.waves,
        potion=s.potion,
    )


def regression(t, old, new, observed):
    trace = replace(t, record="learn")
    native = replace(t, mode="off", actor=None, static=None, head=None, temperature=0)
    ref, pre, pre_query = old.run([native, trace, replace(t, record="dagger")])
    off, demo, plain, full = new.run(
        [
            native,
            replace(native, mode="teacher", record="learn"),
            trace,
            replace(t, record="full_learn"),
        ]
    )
    check(same(ref, off) and same(off, demo), "native or teacher score changed")
    check(same(observed, plain) and same(plain, full), "trace changed summary")
    free = full.steps[(full.steps["mask"] & (full.steps["mask"] - 1)) != 0]
    check(np.array_equal(free, plain.steps), "forced frames changed free decisions")
    for r in (observed, plain, full):
        check(not r.metrics["queries"].any() and not r.metrics["labels"].any(), "unexpected query")
        if r.steps is not None:
            check(
                np.all(r.steps["label"] == -1) and np.all(r.steps["label_cast"] == -1),
                "label in pure trajectory",
            )
    fields = set(plain.steps.dtype.names) - {"label", "label_cast"}
    metrics = set(plain.metrics.dtype.names) - {"inference_ns", "labels", "queries"}
    labels = {}
    for q in (6, 8, 12):
        labelled = new.call(replace(t, record="dagger", queries=q))
        check(identical(plain, labelled, fields), "query changed decision")
        check(np.array_equal(plain.mechanism, labelled.mechanism), "query changed diagnostics")
        check(
            all(np.array_equal(plain.metrics[k], labelled.metrics[k]) for k in metrics),
            "query changed combat metrics",
        )
        count = int(labelled.metrics["queries"].sum())
        valid = int(labelled.metrics["labels"].sum())
        check(0 < valid <= count <= q, "missing annotations")
        labels[str(q)] = {"queries": count, "labels": valid, "dps": float(labelled.score[0])}
    return {
        "seed": t.last_seed,
        "profile": digest(t.profile),
        "actor": digest(t.actor),
        "head": digest(t.head),
        "static": digest(t.static),
        "native_and_teacher": float(off.score[0]),
        "legacy_learn": float(pre.score[0]),
        "legacy_dagger": float(pre_query.score[0]),
        "summary_and_learn": float(plain.score[0]),
        "decisions": plain.decisions,
        "free_decisions": len(plain.steps),
        "unlabelled": True,
        "queries": labels,
        "equal_fields": sorted(fields),
    }


def run(panel):
    binary, previous = digest(DEST / "simc-core"), digest(PREVIOUS / "simc-core")
    rows = []
    with Pool(PREVIOUS, 1) as old, Pool(DEST, 1) as new:
        for i in (AFFECTED, *(j for j in range(80) if j != AFFECTED)):
            t = task(panel, i)
            earlier, current = old.call(t), new.call(t)
            check(
                same(earlier, current) and earlier.decisions == current.decisions,
                f"legacy summary changed on {t.profile.name}",
            )
            rows.append(
                {
                    "profile": t.profile.stem,
                    "seed": t.last_seed,
                    "dps": float(current.score[0]),
                    "decisions": current.decisions,
                }
            )
            if i == AFFECTED:
                fixture = regression(t, old, new, current)
                print(fixture, flush=True)
    check(binary == digest(DEST / "simc-core"), "binary changed during test")
    report = {
        "binary": binary,
        "previous": previous,
        "fixture": fixture,
        "split": "train",
        "spec": KEY,
        "paired_summaries": len(rows),
        "summaries": rows,
    }
    save(OUTPUT / "observer.json", report)
    print(KEY, "paired summaries", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=ROOT / "out/v3/campaign02/panel")
    run(**vars(ap.parse_args()))
