"""Paired diagnostics using only training profiles and a private range of smoke seeds.

The reference build predates the three instrumented class objects. Native
damage is compared to that build and to probes disabled on the current build.
All saved artifacts are diagnostic evidence and are never training examples.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..bridge.engine import DEST, Pool, Task, digest, read, save
from .checks import inspect_trace, require
from .schema import describe
from .summary import INDEX, NAMES, ROGUE, SPECIALIZED, summarize
from .windows import SCHEMA as WINDOWS, pack_frames, reduce_frames

ROOT = Path(__file__).resolve().parents[3]
PREVIOUS = DEST.with_name("second-bridge")
SEED = 30_833_000_000
SCENES = (
    (1, ()),
    (2, ((19, 21, 3), (54, 20, 2))),
    (5, ()),
    (1, ((18, 29, 7), (56, 19, 2))),
)
SECONDS = 90


def training_task(panel, key, info, row, schema, slot):
    prefix = (panel / "train" / key).resolve()
    profile = (panel / "train" / row["profile"]).resolve()
    require(
        profile.parent == prefix
        and profile.name == row["id"] + ".simc"
        and row["id"].startswith("train_")
        and digest(profile) == row["profile_sha256"],
        "invalid training character",
    )
    static = np.fromfile(profile.with_suffix(".f32"), dtype="<f4")
    require(np.allclose(static, row["static"], atol=1e-6), "static/profile mismatch")
    targets, waves = SCENES[int(row["id"].split("_")[-1]) % len(SCENES)]
    return Task(
        info["group"],
        profile,
        targets,
        SECONDS,
        SEED + slot * 10,
        1,
        width=len(schema["features"]),
        mode="teacher",
        record="learn",
        natural=True,
        lag_ms=50,
        lust=-1,
        waves=waves,
    )


def actors(panel, key, info, models, tmp):
    base = panel / "bases" / key
    actors = {}
    if (base / "v1.rly").is_file():
        actors["inherited"] = (
            base / "v1.rly",
            (base / "previous.head") if (base / "previous.head").is_file() else None,
        )
    if models is not None:
        from ..simulate import load_bundle

        bundle = models / f"{key}.relay"
        with zipfile.ZipFile(bundle) as z:
            manifest = json.loads(z.read("manifest.json"))
        folder = Path(tmp) / key
        folder.mkdir()
        load_bundle(
            bundle,
            folder,
            protocol=manifest["protocol"],
            key=key,
            tag=info["version"],
            base_digest=manifest["parts"]["v1.rly"],
            head_digest=manifest["parts"]["v2.head"],
        )
        actors["candidate"] = (folder / "v1.rly", folder / "v2.head")
    return actors


def summarize_arm(data, key):
    counts, stats, actions = zip(*data, strict=True)
    measurements = Counter()
    for row in stats:
        measurements.update(row)  # Counter addition would drop exact zeros.
    return dict(
        summarize(np.concatenate(counts), key),
        observations=dict(measurements),
        actions=dict(sum(actions, Counter())),
    )


def run_spec(panel, key, info, rows, index, new, old, output, models, tmp, locked=None):
    schema = read(panel / "bases" / key / "schema.json")
    fields = describe(key, schema)
    loaded = actors(panel, key, info, models, tmp)
    if locked is not None:
        model_root, registered = locked
        old_actor, old_head = loaded["inherited"]
        expected = registered[key]
        require(digest(old_actor) == expected["v1.rly"], "base checksum")
        if "previous.head" in expected:
            require(
                old_head and digest(old_head) == expected["previous.head"],
                "parent checksum",
            )
        for name in ("proposal", "v2"):
            filename = name + ".head"
            if filename in expected:
                path = model_root / key / filename
                require(digest(path) == expected[filename], "wrong diagnostic model")
                loaded[name] = (old_actor, path)
    labels = ["teacher", *loaded]
    observations = {label: [] for label in labels}
    packed = {label: [] for label in labels} if key in WINDOWS else {}
    scores, profiles, seeds, heroes, probes = [], [], [], [], []
    active = np.zeros(128, dtype=bool)
    for i, row in enumerate(rows):
        task = training_task(panel, key, info, row, schema, index * 1000 + i)
        message = f"{key} {row['id']}"
        native = old.call(replace(task, mode="off", record="summary"))
        demo = new.call(task)
        disabled = new.call(replace(task, extended=False))
        require(
            np.array_equal(native.score, demo.score)
            and np.array_equal(native.score, disabled.score),
            "native damage changed: " + message,
        )
        require(
            not disabled.steps["m"].any()
            and not disabled.mechanism["counters"][:, :8].any(),
            "disabled observation retained: " + message,
        )
        for name in ("mask", "x", "a", "cast", "current", "entity"):
            require(
                np.array_equal(demo.steps[name], disabled.steps[name]),
                f"probe changed {name} in {message}",
            )
        results = {"teacher": demo}
        unique = {}
        for label, (actor, head) in loaded.items():
            group = (actor, digest(head) if head else None)
            if group not in unique:
                t = replace(
                    task,
                    mode="pure",
                    actor=actor,
                    head=head,
                    static=task.profile.with_suffix(".f32"),
                )
                unique[group] = new.call(t)
            results[label] = unique[group]
        for label, r in results.items():
            try:
                trace, actions = inspect_trace(r, schema, key)
            except ValueError as exc:
                raise ValueError(f"{message} {label}: {exc}") from exc
            if key == ROGUE:
                # Count only intervals bounded by two decisions in the same
                # third. A proc straddling a boundary cannot be assigned safely.
                times = r.steps["x"][:, 0]
                start = np.r_[0.0, times[:-1]]
                windows = 0
                for third in range(3):
                    inside = (start >= third * SECONDS / 3) & (
                        times < (third + 1) * SECONDS / 3
                    )
                    windows += int(
                        np.all(np.any(r.steps["m"][inside, 123:125] > 0, axis=0))
                    )
                trace["both_poisons_each_third"] = int(windows == 3)
            observations[label].append((r.mechanism["counters"], trace, actions))
            if packed:
                packed[label].append(pack_frames(key, r.steps, schema["actions"]))
            active |= np.any(r.steps["m"] != 0, axis=0)
        if i < 2:
            full = new.call(replace(task, record="full_learn"))
            s = full.steps
            free = s[(s["mask"] & (s["mask"] - np.uint64(1))) != 0]
            require(
                np.array_equal(full.score, demo.score)
                and np.array_equal(full.mechanism, demo.mechanism)
                and np.array_equal(free["m"], demo.steps["m"]),
                "forced frames modified decisions: " + message,
            )
            probes.append({"id": row["id"], "full": len(s), "free": len(free)})
        scores.append([native.score[0], *(r.score[0] for r in results.values())])
        profiles.append(row["id"])
        seeds.append(task.last_seed)
        heroes.append(row["hero"])
    archive = output / (key + ".npz")
    counters = np.stack(
        [np.concatenate([r[0] for r in observations[name]]) for name in labels]
    )
    series = {
        "decision_" + label: np.concatenate(values) for label, values in packed.items()
    }
    np.savez_compressed(
        archive,
        counters=counters,
        columns=NAMES,
        arms=labels,
        scores=scores,
        score_arms=["native", *labels],
        profile=profiles,
        seed=seeds,
        hero=heroes,
        **series,
    )
    data = {
        "spec": key,
        "rows": len(rows),
        "native_equal": True,
        "disabled_equal": True,
        "full_checks": probes,
        "active_fields": [
            f["name"] for f, used in zip(fields, active, strict=True) if used
        ],
        "schema": fields,
        "archive": archive.name,
        "sha256": digest(archive),
        "models": {
            label: {"base": digest(actor), "head": digest(head) if head else None}
            for label, (actor, head) in loaded.items()
        },
        "arms": {
            name: summarize_arm(samples, key) for name, samples in observations.items()
        },
    }
    if packed:
        for i, label in enumerate(labels):
            data["arms"][label]["decision_windows"] = reduce_frames(
                key, series["decision_" + label], counters[i, :, INDEX["frames"]]
            )
    if key == ROGUE:
        for i, label in enumerate(labels):
            c = counters[i]
            both = (c[:, INDEX["lethal"]] == 1) & (c[:, INDEX["lethal_second"]] == 2)
            active_both = (c[:, INDEX["deadly_hits"]] > 0) & (
                c[:, INDEX["amplifying_hits"]] > 0
            )
            loaded_first = c[:, INDEX["apply_poison"]] > 0
            first = np.maximum(
                c[:, INDEX["first_deadly_at"]], c[:, INDEX["first_amplifying_at"]]
            )
            last = np.minimum(
                c[:, INDEX["last_deadly_at"]], c[:, INDEX["last_amplifying_at"]]
            )
            data["arms"][label]["poison_windows"] = {
                "precombat_applied": int(loaded_first.sum()),
                "deadly_and_amplifying": int(both.sum()),
                "both_in_first_and_last_thirds": int(
                    (
                        active_both & (first <= SECONDS / 3) & (last >= SECONDS * 2 / 3)
                    ).sum()
                ),
            }
            require(np.all(loaded_first), "apply_poison did not run")
            require(
                np.all(active_both[both]), "configured poisons did not both trigger"
            )
    save(output / (key + ".json"), data)
    return {
        k: data[k]
        for k in ("rows", "native_equal", "disabled_equal", "archive", "sha256", "arms")
    }


def run(
    job,
    output,
    *,
    keys=SPECIALIZED,
    limit=48,
    other_anchors=False,
    engines=DEST,
    reference=PREVIOUS,
    models=None,
    sealed=False,
    resume=False,
):
    job, output = job.resolve(), output.resolve()
    panel = job / "panel"
    specs = read(panel / "protocol.json")["specs"]
    manifest = read(panel / "train/manifest.json")["specs"]
    require(
        0 < limit <= 1000 and keys and set(keys) <= specs.keys(),
        "invalid spec or training limit",
    )
    selected = sorted(specs if other_anchors else keys)
    groups = {specs[key]["group"] for key in selected}
    output.mkdir(exist_ok=True, parents=True)
    report = {
        "protocol": digest(panel / "protocol.json"),
        "split": "train",
        "seconds": SECONDS,
        "scenes": SCENES,
        "seed_base": SEED,
        "training_manifest": digest(panel / "train/manifest.json"),
        "engines": {g: digest(engines / ("simc-" + g)) for g in groups},
        "reference": {g: digest(reference / ("simc-" + g)) for g in groups},
        "specs": {},
    }
    locked = None
    if sealed:
        require(models is None, "choose only models registered by the experiment")
        state = read(job / "verified.json")
        require(
            state["valid"] and state["protocol"] == report["protocol"],
            "closed audit required",
        )
        run_dir = job / ("results" if state["dry"] else "archive/run")
        s = read(run_dir / "state.json")
        path = run_dir / "test.lock.json"
        require(
            s["phase"] in ("complete", "partial")
            and s["protocol"] == report["protocol"]
            and s["test_lock"] == digest(path),
            "unlocked models",
        )
        report["test_lock"] = digest(path)
        locked = (run_dir / "models", read(path)["models"])
    identity = {
        **{k: v for k, v in report.items() if k != "specs"},
        "scenes": json.loads(json.dumps(SCENES)),
        "sources": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("audit", "summary", "schema", "checks", "windows")
        },
        "sizes": {
            k: min(len(manifest[k]), limit if k in keys else 2) for k in selected
        },
        "schemas": {k: digest(panel / "bases" / k / "schema.json") for k in selected},
        "bases": {
            k: {
                f: digest(panel / "bases" / k / f)
                for f in ("v1.rly", "previous.head")
                if (panel / "bases" / k / f).is_file()
            }
            for k in selected
        },
        "candidates": {k: digest(models / (k + ".relay")) for k in selected}
        if models
        else {},
    }
    receipt = output / "progress.json"
    completed = {}
    if resume and receipt.is_file():
        saved = read(receipt)
        require(saved["identity"] == identity, "diagnostic settings changed")
        completed = saved["completed"]
        require(set(completed) <= set(selected), "extra completed spec")
    else:
        save(receipt, dict(identity=identity, completed=completed))
    with (
        Pool(engines, 1) as new,
        Pool(reference, 1) as old,
        tempfile.TemporaryDirectory() as tmp,
    ):
        for i, key in enumerate(sorted(specs)):
            if key not in selected:
                continue
            rows = manifest[key][: (limit if key in keys else 2)]
            if key in completed:
                path = output / (key + ".json")
                require(digest(path) == completed[key], "resume receipt changed")
                saved = read(path)
                require(
                    saved["rows"] == len(rows)
                    and saved["spec"] == key
                    and saved["sha256"] == digest(output / (key + ".npz")),
                    "partial diagnostic",
                )
                report["specs"][key] = {
                    k: saved[k]
                    for k in (
                        "rows",
                        "native_equal",
                        "disabled_equal",
                        "archive",
                        "sha256",
                        "arms",
                    )
                }
                continue
            report["specs"][key] = run_spec(
                panel, key, specs[key], rows, i, new, old, output, models, tmp, locked
            )
            completed[key] = digest(output / (key + ".json"))
            save(receipt, dict(identity=identity, completed=completed))
            print(key, len(rows), "configurations verified", flush=True)
    for g, sha in report["engines"].items():
        require(
            digest(engines / ("simc-" + g)) == sha,
            "engine changed during diagnostic, rerun",
        )
        require(
            digest(reference / ("simc-" + g)) == report["reference"][g],
            "reference changed during diagnostic",
        )
    save(output / "summary.json", report)
    from .report import render

    render(output)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "out/v3/mechanics")
    p.add_argument("--engines", type=Path, default=DEST)
    p.add_argument("--reference", type=Path, default=PREVIOUS)
    p.add_argument(
        "--models",
        type=Path,
        help="optional directory containing sealed <spec>.relay bundles",
    )
    p.add_argument("--keys", nargs="+", default=SPECIALIZED)
    p.add_argument("--other-anchors", action="store_true")
    p.add_argument(
        "--sealed",
        action="store_true",
        help="Use locked previous, proposal and submitted heads",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=48)
    args = p.parse_args()
    run(
        args.job,
        args.out,
        keys=args.keys,
        limit=args.limit,
        other_anchors=args.other_anchors,
        engines=args.engines,
        reference=args.reference,
        models=args.models,
        sealed=args.sealed,
        resume=args.resume,
    )
