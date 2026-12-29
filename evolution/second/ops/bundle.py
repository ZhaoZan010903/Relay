"""Allowlisted campaign builder. Historical blind runs and credentials cannot enter the archive."""

from __future__ import annotations
from pathlib import Path
import argparse, tarfile, tempfile, subprocess, os, shutil, secrets
from ..design import prepare, read, digest, save, check, atomic, LEADS

ROOT = Path(__file__).resolve().parents[3]
MODULES = [
    "rotation_lab/__init__.py",
    "rotation_lab/scenarios.py",
    "rotation_lab/statistics.py",
    "rotation_lab/config/subtlety.json",
    *("evolution/arena/" + f + ".py" for f in ("__init__", "engine", "learn")),
    *(
        "evolution/second/" + f + ".py"
        for f in (
            "__init__",
            "runtime",
            "design",
            "cost",
            "selection",
            "training",
            "evaluation",
            "controller",
            "publish",
            "scores",
            "learner/__init__",
            "learner/batch",
            "learner/model",
            "learner/train",
            "bridge/__init__",
            "bridge/engine",
            "ops/__init__",
            "ops/node",
            "ops/roster_probe",
            "ops/sync_node",
        )
    ),
]
BLOCK = 9 * 1024**2
ENGINES = ["core", "extra", "sub", "team"]


def archive(path, pairs):
    with tarfile.open(path, "x") as tar:
        for file, name in pairs:
            check(file.is_file() and not file.is_symlink(), "unexpected path " + str(file.name))
            meta = tar.gettarinfo(str(file), arcname=name)
            meta.mtime = 0
            meta.uid = meta.gid = 0
            meta.uname = meta.gname = ""
            meta.mode = 0o700 if name.startswith("engines/simc-") else 0o600
            with file.open("rb") as src:
                tar.addfile(meta, src)


def blocks(folder, label, files):
    with tempfile.TemporaryDirectory(dir=folder) as work:
        temp = Path(work) / "pack.tar"
        archive(temp, files)
        target = temp.with_suffix(".zst")
        subprocess.run(
            ["zstd", "-T1", "--long=29", "-5", "-q", str(temp), "-o", str(target)], check=True
        )
        parts = []
        with target.open("rb") as stream:
            while chunk := stream.read(BLOCK):
                name = f"{label}{len(parts):03d}.zst"
                dest = folder / name
                atomic(dest, chunk)
                parts.append(dict(name=name, bytes=len(chunk), sha=digest(dest)))
        return dict(parts=parts, raw=temp.stat().st_size, sha=digest(temp), size=target.stat().st_size)


def binaries(folder, bin_dir):
    folder.mkdir(exist_ok=True, parents=True)
    files = [(bin_dir / ("simc-" + k), "engines/simc-" + k) for k in ENGINES]
    proof = {k: digest(p) for k, (p, _) in zip(ENGINES, files)}
    receipt = folder / "engines.json"
    if receipt.exists():
        old = read(receipt)
        if old["proof"] == proof and all(digest(folder / a["name"]) == a["sha"] for a in old["parts"]):
            return old
    packed = blocks(folder, "e", files)
    check(all(digest(p) == proof[k] for k, (p, _) in zip(ENGINES, files)), "engine changed during build")
    save(receipt, dict(packed, proof=proof))
    return read(receipt)


def continuation_nonce(previous, requested=None):
    from ..sampling.lineage import check_ordinal

    ancestors = previous.get("lineage", {}).get("ancestors", []) + [previous["nonce"]]
    if requested is not None:
        check_ordinal(requested, ancestors)
        return requested
    for _ in range(400):
        candidate = secrets.randbelow(899999) + 100000
        if all(abs(candidate - a) >= 10000 for a in ancestors):
            return candidate
    raise ValueError("no free validation seed range within the current protocol")


def package(folder, bin_dir, minimum, nonce, src, cache, *, only_engines=False, parent=None):
    engine = binaries(cache, bin_dir)
    print("ENGINE_PAYLOAD", engine["size"], flush=True)
    if only_engines:
        return
    if parent is not None:
        from ..sampling.lineage import parent_files
        from ..sampling.generate import run as generate
        from ..sampling.verify import verify
        from ..carry import inherit, bind_pilot
        from ..verify_run import validate

        check(not folder.exists(), "use a new continuation directory")
        validate(parent, write=False)
        _, previous, _, _ = parent_files(parent)
        nonce = continuation_nonce(previous, nonce)
        if src is None:
            src = folder.with_name(folder.name + "-fixtures")
            if not (src / "audit.json").exists():
                generate(src, minimum, nonce + 19_000_000, parent=parent)
            verify(src)
    if src is None:
        src = ROOT / "out/v2/sampling/pack"
    folder.mkdir(exist_ok=False, parents=True)
    nonce = nonce or secrets.randbelow(899999) + 100000
    legacy = ROOT / "out/arena/panel"
    plan = prepare(src, legacy, bin_dir, folder / "panel", minimum=minimum, nonce=nonce)
    if parent is not None:
        plan = inherit(parent, folder / "panel")
    from ..review.manifest_audit import verify_inputs

    check(set(verify_inputs(folder / "panel", plan)["splits"]["train"]) == set(plan["specs"]),
          "missing configuration groups")
    check(plan["engines"] == engine["proof"], "stale build")
    smoke = ["mage_fire", "rogue_subtlety", "evoker_devastation", "evoker_augmentation", *LEADS]
    prepare(src, legacy, bin_dir, folder / "pilot", minimum=minimum, nonce=nonce, subset=smoke)
    if parent is not None:
        bind_pilot(folder / "panel", folder / "pilot")
    transfer = folder / "payload"
    transfer.mkdir()
    for a in engine["parts"]:
        shutil.copyfile(cache / a["name"], transfer / a["name"])
    files = [(ROOT / name, name) for name in MODULES]
    for d in ("panel", "pilot"):
        for path in sorted((folder / d).rglob("*")):
            if path.is_file():
                files.append((path, path.relative_to(folder).as_posix()))
    for p, name in files:
        if name in MODULES:
            target = folder / "src" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    app = blocks(transfer, "c", files)
    details = dict(
        archives=[engine, app],
        protocol=digest(folder / "panel/protocol.json"),
        pilot=digest(folder / "pilot/protocol.json"),
        nonce=nonce,
        files={s: digest(p) for p, s in files if s in MODULES},
    )
    save(folder / "delivery.json", details)
    print("CAMPAIGN", len(plan["specs"]), details["protocol"][:16], app["size"], flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--bin-dir", type=Path, default=ROOT / "build/third-bridge")
    p.add_argument("--cache", type=Path, default=ROOT / "out/v3/engine-cache")
    p.add_argument("--pack", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--minimum", type=int, default=300)
    p.add_argument("--nonce", type=int)
    p.add_argument("--only-engines", action="store_true")
    a = p.parse_args()
    package(
        a.folder,
        a.bin_dir,
        a.minimum,
        a.nonce,
        a.pack,
        a.cache,
        only_engines=a.only_engines,
        parent=a.parent,
    )


if __name__ == "__main__":
    main()
