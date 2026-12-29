"""Replay a local profile with the locked actor and optional same-seed controls."""

from __future__ import annotations
import argparse, hashlib, json, os, struct, tempfile, zipfile, zlib
from dataclasses import replace
from pathlib import Path
import numpy as np
from .design import Scene, check, digest, read, save, atomic, TARGETS
from .bridge.engine import Pool, Task, DEST
from .scores import paired
from .mechanics.summary import summarize


def load_bundle(
    bundle: Path, directory: Path, *, protocol, key, base_digest, head_digest, tag
):
    """Validate both parts of one feed-forward policy without Torch or pickle."""
    check(bundle.is_file() and bundle.stat().st_size < 8_000_000, "model file")
    with zipfile.ZipFile(bundle) as z:
        names = ("v1.rly", "v2.head", "manifest.json")
        check(
            sorted(z.namelist()) == sorted(names)
            and all(f.file_size <= 4_000_000 for f in z.infolist()),
            "model container layout",
        )
        manifest = json.loads(z.read("manifest.json"))
        check(
            manifest["version"] == 2
            and manifest["key"] == key
            and manifest["protocol"] == protocol
            and manifest["kind"] == "single-mlp",
            "policy not compatible",
        )
        parts = {name: z.read(name) for name in names[:2]}
    for name, expected in [("v1.rly", base_digest), ("v2.head", head_digest)]:
        b = parts[name]
        check(
            hashlib.sha256(b).hexdigest() == manifest["parts"][name] == expected,
            "changed weight bytes",
        )
        check(zlib.crc32(b[8:-4]) == int.from_bytes(b[-4:], "little"), "model CRC")
    old, new = parts["v1.rly"], parts["v2.head"]
    check(
        old.startswith(b"RLYACT01") and new.startswith((b"RLYV2R02", b"RLYV3R01")),
        "ABI mismatch",
    )
    n1, h1, h2, a1, ident, mixed = struct.unpack_from("<6I", old, 8)
    n2, a2, width, tag2, flags, prior_crc = struct.unpack_from("<6I", new, 8)
    check(
        (n1, a1, ident) == (n2, a2, tag2)
        and ident == tag
        and (flags == 7 or (new.startswith(b"RLYV3R01") and flags == 23))
        and width == 656
        and mixed == 0
        and 1 <= n1 <= 512
        and 0 < h1 <= 256
        and 0 < h2 <= 256
        and 1 <= a1 <= 64
        and prior_crc == int.from_bytes(old[-4:], "little"),
        "model schema mismatch",
    )
    for name, data in parts.items():
        atomic(directory / name, data)
    return n1


def locate(root):
    panel = root / "panel"
    run = (
        root / "archive" / "run"
        if (root / "archive/run").is_dir()
        else root / "results"
    )
    s = read(run / "state.json")
    check(
        s["phase"] in ("complete", "partial")
        and s["protocol"]
        == digest(panel / "protocol.json")
        == (panel / "protocol.sha256").read_text().strip()
        and digest(run / "test.lock.json") == s["test_lock"]
        and digest(run / "results.json") == s["artifacts"]["results"],
        "a closed campaign with a test lock is required",
    )
    return panel, run, s


def replay_controls(run, key, manifest, task):
    """Re-use exact aliases only. Never select a weight on replay scores."""
    hashes = {manifest["v2.head"]: "v2"}
    extra, aliases = {}, {}
    for label in ("previous", "proposal"):
        name = label + ".head"
        if name not in manifest:
            continue
        path = run / "models" / key / name
        sha = manifest[name]
        check(digest(path) == sha, "comparison head changed")
        if sha in hashes:
            aliases[label] = hashes[sha]
        else:
            hashes[sha] = label
            extra[label] = replace(task, head=path)
    return extra, aliases


def compare(
    root,
    character,
    folder,
    engines,
    *,
    n=8,
    targets=1,
    seconds=180,
    waves=(),
    seed=181_000_000_001,
    lag=50,
    lust=-1,
    potion=None,
    takeover=0,
    workers=2,
    fixed_team=False,
    trace_at=None,
    controls=False,
):
    check(
        170_000_000_000 <= seed < 190_000_000_000 and 2 <= n <= 4096,
        "use independent replay seeds and 2..4096 pairs",
    )
    check(trace_at is None or 0 <= trace_at < seconds, "trace start outside encounter")
    panel, run, s = locate(root)
    plan = read(panel / "protocol.json")
    if engines == DEST and plan["protocol"] < 5:
        engines = DEST.with_name("second-bridge")
    # Reading frozen models does not require the external SimC database.
    from .sampling.encode_profile import convert

    directory = convert(character, folder, fixed_team=fixed_team)
    meta = read(directory / "metadata.json")
    key = meta["spec"]
    check(key in s["specs"], "no matching specialist")
    role = plan["specs"][key]
    check(
        role["group"] == meta["group"]
        and digest(engines / ("simc-" + role["group"]))
        == plan["engines"][role["group"]],
        "use the exact same engine build",
    )
    check(
        meta["schema_sha256"] == plan["static_hash"]
        and digest(directory / "actor.simc") == meta["profile_sha256"]
        and digest(directory / "static.f32") == meta["static_sha256"],
        "profile not paired with its static data",
    )
    m = read(run / "test.lock.json")["models"][key]
    artifact = read(run / "results.json")["specs"][key]["model"]
    bundle = run / "actors" / (key + ".relay")
    check(digest(bundle) == artifact["sha"], "model archive changed")
    scene = Scene(
        key, "local", targets, seconds, tuple(waves), lust, lag, takeover, potion
    )
    clock = Task(
        group=role["group"],
        profile=directory / "actor.simc",
        targets=targets,
        seconds=seconds,
        base=seed,
        count=n,
        mode="off",
        record="summary",
        waves=scene.waves,
        natural=True,
        potion=potion,
        lag_ms=lag,
        lust=lust,
        takeover=takeover,
    )
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        width = load_bundle(
            bundle,
            d,
            protocol=s["protocol"],
            key=key,
            tag=role["version"],
            base_digest=m["v1.rly"],
            head_digest=m["v2.head"],
        )
        old = replace(clock, mode="pure", actor=d / "v1.rly", width=width)
        new = replace(old, head=d / "v2.head", static=directory / "static.f32")
        tasks = {"native": clock, "v1": old, "v2": new}
        aliases = {}
        if controls:
            other, aliases = replay_controls(run, key, m, new)
            tasks.update(other)
            if not takeover and plan["protocol"] >= 5:
                tasks["observer"] = replace(clock, mode="teacher", width=width)
        with Pool(engines, min(workers, len(tasks))) as pool:
            results = dict(zip(tasks, pool.run(tasks.values()), strict=True))
            for name, parent in aliases.items():
                results[name] = results[parent]
            native, policy = results["native"], results["v2"]
            observer = results.pop("observer", native)
            check(
                np.array_equal(native.score, observer.score),
                "observation changed native score",
            )
            if trace_at is not None:
                from .inference.trace import trajectory

                record = trajectory(
                    pool,
                    new,
                    panel,
                    key,
                    directory,
                    trace_at,
                    role["version"],
                    artifact["sha"],
                )
    if takeover:
        for field in (
            "prefix_damage",
            "takeover_time",
            "prefix_calls",
            "prefix_potion_used",
        ):
            check(
                all(
                    np.array_equal(native.metrics[field], r.metrics[field])
                    for r in results.values()
                ),
                "prefix mismatch",
            )
    check(np.all(native.score > 0), "zero baseline")
    score = paired(
        native.score[None, :],
        policy.score[None, :],
        [seed],
        1,
        0.1,
        eligible=False,
        stride=clock.stride,
    )
    out = dict(
        dry_run=plan["dry"],
        exploratory=True,
        spec=key,
        metric=role["metric"],
        pairs=n,
        gear=meta["gear_sha256"],
        talents=meta["talent_sha256"],
        static=meta["static_sha256"],
        engine=plan["engines"][role["group"]],
        policy=artifact["sha"],
        scene=vars(scene),
        means={name: float(r.score.mean()) for name, r in results.items()},
        relative=score["gain"],
        pairs_se=float(np.sqrt(score["variance"])),
        first_seed=seed + 1,
        stride=clock.stride,
        last_seed=clock.last_seed,
    )
    counters = {}
    if controls:
        out["aliases"] = aliases
        out["heads"] = {
            label: m[label + ".head"]
            for label in ("previous", "proposal", "v2")
            if label in results
        }
        out["differences"] = {}
        for label, other in results.items():
            if label in ("native", "v2"):
                continue
            if np.all(other.score > 0):
                difference = paired(
                    other.score[None, :],
                    policy.score[None, :],
                    [seed],
                    1,
                    0.1,
                    eligible=False,
                    stride=clock.stride,
                )
                out["differences"]["v2_vs_" + label] = dict(
                    relative=difference["gain"],
                    pairs_se=float(np.sqrt(difference["variance"])),
                )
        if plan["protocol"] >= 5:
            out["mechanisms"] = {}
            out["decision_frames"] = {}
            for label, r in dict(results, native=observer).items():
                check(r.mechanism is not None, "missing replay diagnostics")
                counters["mechanism_" + label] = r.mechanism
                out["mechanisms"][label] = summarize(r.mechanism, key)
                # Observe mode follows the exact native prefix and event hooks.
                # It does not gather native decision frames during a takeover.
                out["decision_frames"][label] = (
                    "full" if not takeover else None if label == "native" else "suffix"
                )
    np.savez_compressed(
        directory / "pairs.npz",
        seed=seed + 1 + np.arange(n) * clock.stride,
        **{name: r.score for name, r in results.items()},
        **counters,
        metrics=policy.metrics,
    )
    out["proof"] = digest(directory / "pairs.npz")
    if trace_at is not None:
        out["trace"] = record
    save(directory / "comparison.json", out)
    return directory, out


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--engines", type=Path, default=DEST)
    p.add_argument("--targets", choices=TARGETS, type=int, default=1)
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--takeover", type=int, default=0)
    p.add_argument(
        "--trace-at",
        type=float,
        help="另做独立种子单场回放，从指定秒数选取最多 16 个 C++ 输入",
    )
    p.add_argument("--lag", type=int, default=50)
    p.add_argument("--lust", type=int, default=-1)
    p.add_argument("--potion", choices=["default", "on", "off"], default="default")
    p.add_argument(
        "--wave",
        type=int,
        nargs=3,
        action="append",
        metavar=("START", "DURATION", "ADDS"),
    )
    p.add_argument("--fixed-team", action="store_true")
    p.add_argument(
        "--controls",
        action="store_true",
        help="加入已封存的上轮权重和独立候选，输出各组机制计数",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=181_000_000_001)
    a = p.parse_args()
    directory, stats = compare(
        a.campaign,
        a.profile,
        a.out,
        a.engines,
        n=a.pairs,
        targets=a.targets,
        seconds=a.seconds,
        waves=tuple(map(tuple, a.wave or [])),
        seed=a.seed,
        lag=a.lag,
        lust=a.lust,
        potion={"on": True, "off": False, "default": None}[a.potion],
        takeover=a.takeover,
        workers=a.workers,
        fixed_team=a.fixed_team,
        trace_at=a.trace_at,
        controls=a.controls,
    )
    print("探索性模拟", stats["spec"], stats["metric"], stats["pairs"], "对")
    for k, value in stats["means"].items():
        print(k, f"{value:,.1f}")
    print(
        f"提交模型相对原版 {stats['relative']:+.2%}，配对标准误 {stats['pairs_se']:.2%}"
    )
    if "v2_vs_previous" in stats.get("differences", {}):
        change = stats["differences"]["v2_vs_previous"]
        print(
            f"提交模型相对上轮 {change['relative']:+.2%}，配对标准误 {change['pairs_se']:.2%}"
        )
    print(directory / "comparison.json")
    if "trace" in stats:
        r = stats["trace"]
        print(f"独立诊断 {r['decisions']} 个自由决策，导出 {r['frames']} 个 C++ 回放帧")
        print(directory / "decisions.csv")


if __name__ == "__main__":
    main()
