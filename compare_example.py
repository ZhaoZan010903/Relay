"""Optional paired simulation diagnostic. Requires a matching external Relay/SimC engine."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys


def summarize(rows):
    print("scenario         pairs     APL DPS   Relay DPS    change")
    for scene in ("1", "3", "5", "1-3-1-5-1"):
        group = [r for r in rows if r[0] == scene]
        if len(group) != 256 or len(set(r[1] for r in group)) != len(group):
            raise ValueError("Incomplete comparison")
        a = sum(float(r[2]) for r in group) / len(group)
        b = sum(float(r[3]) for r in group) / len(group)
        print(f"{scene:15}  {len(group):5}  {a:10,.0f}  {b:10,.0f}   {b/a-1:+7.2%}")


def simulate(engines, profile, build):
    from evolution.second.bridge.engine import Pool, Task

    key = "shaman_enhancement"
    meta = json.loads((ROOT / "results/shaman-run.json").read_text())
    model = json.loads((ROOT / "index.json").read_text())["models"][key]
    parts = build / "models" / key
    static = profile.with_suffix(".f32")
    inputs = {
        engines / "simc-core": meta["engine_sha256"],
        profile: meta["profile_sha256"],
        static: meta["static_sha256"],
        **{parts / name: h for name, h in model["parts"].items()},
    }
    for path, expected in inputs.items():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect file: {path}")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["scenario", "seed", "apl_dps", "relay_dps"])
    with Pool(engines, 1) as pool:
        for name, count, waves in [
            ("1", 1, ()), ("3", 3, ()), ("5", 5, ()),
            ("1-3-1-5-1", 1, ((30, 30, 2), (90, 30, 4))),
        ]:
            apl = Task(group="core", profile=profile, targets=count, seconds=150,
                       base=181_035_000_000, count=256, mode="off", waves=waves,
                       natural=True, potion=False, lag_ms=50, lust=-1)
            policy = replace(apl, mode="pure", actor=parts / "v1.rly",
                             head=parts / "v2.head", width=model["features"], static=static)
            ref, candidate = pool.run([apl, policy])
            for i, (a, b) in enumerate(zip(ref.score, candidate.score, strict=True), 1):
                writer.writerow([name, apl.base + i, float(a), float(b)])


ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    opts = parser.parse_args()
    if opts.engines and opts.profile:
        simulate(opts.engines, opts.profile, opts.build)
    elif opts.engines or opts.profile:
        parser.error("Supply both --engines and --profile")
    else:
        with (ROOT / "results/shaman-pairs.csv").open(newline="") as f:
            reader = csv.reader(f)
            next(reader)
            summarize(list(reader))
