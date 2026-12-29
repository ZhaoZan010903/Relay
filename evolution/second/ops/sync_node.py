"""Atomic, incremental, caller-pulled checkpoint archives from a single approved run."""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

BLOCK = 9 * 1024**2


def h(value):
    return hashlib.sha256(value).hexdigest()


def encode(d):
    return json.dumps(
        d, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def dump(path, raw):
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(raw)
    part.replace(path)


def get(root, name):
    path = root / name
    return json.loads(path.read_bytes()) if path.is_file() else {}


def tree_meter(pid):
    """Sample only descendants of the verified controller launcher.

    Nested SimC workers can live outside the cgroup visible to a notebook.
    Include waited children of each live process as well as running workers.
    Small races around wait4 make interval samples approximate. Never use this
    stream in the training loop or as a replacement for the wait4 ledger.
    """
    pending = [int(pid)]
    seen = set()
    ticks, skipped = 0, 0
    while pending and len(seen) < 256:
        current = pending.pop()
        if current in seen:
            continue
        proc = Path("/proc") / str(current)
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if current != int(pid) and int(fields[1]) not in seen:
                continue
            ticks += sum(map(int, fields[11:15]))
            seen.add(current)
            for children in (proc / "task").glob("*/children"):
                try:
                    pending.extend(map(int, children.read_text().split()))
                except (OSError, ValueError):
                    skipped += 1
        except (IndexError, OSError, ValueError):
            skipped += 1
    return dict(
        cpu_seconds=ticks / os.sysconf("SC_CLK_TCK"),
        processes=len(seen),
        missed=skipped,
    )


def poll(root):
    data = get(root, "node.json")
    stage = data.get("phase", "waiting")
    target = "run" if (root / "run/state.json").exists() else "smoke"
    progress = get(root, target + "/progress.json")
    if stage == "cross_mode":
        checked = get(root, "smoke/coverage.json")
        progress = dict(phase="cross_mode", step=checked.get("checked", 0),
                        s=round(checked.get("elapsed", 0), 1), episodes=5 * checked.get("checked", 0))
    meter = get(root, target + "/meter.json")
    alive = False
    if data.get("pid"):
        path = Path("/proc") / str(data["pid"]) / "cmdline"
        alive = path.exists() and b"evolution.second.ops.node" in path.read_bytes()
    sample = {}
    if alive and stage == "training" and target == "run":
        try:
            sample = tree_meter(data["pid"])
        except (OSError, ValueError, AttributeError):
            pass
    return dict(
        node=stage,
        progress=progress,
        device=get(root, "platform.json"),
        meter=meter,
        sample=sample,
        session_phase=target,
        alive=alive,
        stamp=time.time(),
    )


def allowed_files(root, tag, final):
    include = [
        "node.json",
        "platform.json",
        "smoke/state.json",
        "smoke/results.json",
        "smoke/ranking.csv",
        "smoke/progress.json",
        "smoke/coverage.json",
        "smoke/resources.jsonl",
    ]
    if final:
        include += ["node.log", "smoke.log", "run.log"]
    for name in include:
        file = root / name
        if file.is_file() and not file.is_symlink():
            yield name, file.read_bytes()
    run = root / "run"
    state = run / "state.json"
    if not state.is_file():
        return
    # Capture this single immutable commit first. Only files already referenced
    # in it are required for restart. Hidden partials and scratch are skipped.
    commit = state.read_bytes()
    s = json.loads(commit)
    yield "run/state.json", commit
    for file in sorted(run.rglob("*")):
        name = file.relative_to(run)
        if (
            not file.is_file()
            or file.is_symlink()
            or name.parts[0] in ("inputs", "scratch", "state.json")
            or any(p.startswith(".") for p in name.parts)
            or file.name.endswith(".partial")
        ):
            continue
        if name.parts[0] == "log" and int(file.stem) >= s["serial"]:
            continue
        if (
            name.parts[0] == "models"
            and name.name not in s["specs"][name.parts[1]]["files"]
        ):
            continue
        if (
            name.parts[0] == "replay"
            and file.stem not in s["specs"][name.parts[1]]["evidence"]
        ):
            continue
        if (
            name.parts[0] == "generations"
            and int(file.name.split(".")[0]) > s["specs"][name.parts[1]]["generation"]
        ):
            continue
        if (
            file.name.endswith(".lock.json")
            and file.name.split(".")[0] + "_lock" not in s
        ):
            continue
        if (
            name.parts[0] in ("dev", "test", "extra")
            and int(file.stem.split("-")[1]) > s[name.parts[0] + "_done"]
        ):
            continue
        yield "run/" + name.as_posix(), file.read_bytes()


def bundle(root, tag, since, number, final=False):
    cache = root / "snapshots"
    cache.mkdir(exist_ok=True)
    desc = cache / ("%04d.json" % number)
    if desc.exists():
        return get(cache, desc.name)
    if since:
        previous = get(cache, "%04d.table" % since)
        if not previous:
            raise RuntimeError("baseline missing")
    else:
        previous = {}
    table = {}
    archive = cache / ("%04d.zip" % number)
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        for name, raw in allowed_files(root, tag, final):
            sha = h(raw)
            table[name] = sha
            if sha != previous.get(name):
                z.writestr(
                    name,
                    raw,
                    compress_type=zipfile.ZIP_STORED
                    if name.endswith((".npz", ".relay"))
                    else zipfile.ZIP_DEFLATED,
                )
        z.writestr("index.json", encode(table))
    pieces = []
    with archive.open("rb") as f:
        while raw := f.read(BLOCK):
            stem = f"{tag}-r{number:04d}-{len(pieces):03d}.bin"
            dump(root.parent / stem, raw)
            pieces.append([stem, len(raw), h(raw)])
    archive.unlink()
    report = dict(
        since=since,
        id=number,
        final=final,
        parts=pieces,
        index=h(encode(table)),
        count=len(table),
    )
    dump(cache / ("%04d.table" % number), encode(table))
    dump(desc, encode(report))
    return report
