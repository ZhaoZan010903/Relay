"""Inspect an example decision or measure the warmed C++ policy using Python's stdlib."""
from pathlib import Path
import argparse
import csv
import json
import math
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def replay(build, spec, repeats):
    raw = (ROOT / "examples" / (spec + ".frame")).read_bytes()
    if raw[:8] != b"RLYFRM03":
        raise ValueError("Unexpected example format")
    configs, width, actions, cfg, tag, rows = struct.unpack_from("<6I", raw, 8)
    schema = json.loads((ROOT / "schema" / (spec + ".json")).read_bytes())
    if (configs, width, actions, cfg, tag) != (
        1, len(schema["features"]), len(schema["actions"]), 656, schema["schema_id"]
    ):
        raise ValueError("Wrong example schema")
    prefix = 32 + 4 * cfg
    stride = 8 + 4 * (width + 256 + 96 + 128) + 64 + 4
    if len(raw) != prefix + rows * stride or not 1 <= rows <= 16:
        raise ValueError("Unexpected example size")
    payload = raw[:28] + struct.pack("<I", rows * repeats) + raw[32:prefix] + raw[prefix:] * repeats
    folder = build / "models" / spec
    output = subprocess.run(
        [build / "relay_replay", folder / "v1.rly", folder / "v2.head"],
        input=payload, stdout=subprocess.PIPE, check=True,
    ).stdout
    layout = struct.Struct(f"<If{actions}fqi{8 * actions}f")
    if len(output) != rows * repeats * layout.size:
        raise ValueError("Truncated replay")
    for i in range(rows * repeats):
        a, _, *scores = layout.unpack_from(output, i * layout.size)
        ns, target = scores[actions:actions + 2]
        offset = prefix + (i % rows) * stride
        mask = struct.unpack_from("<Q", raw, offset)[0]
        if not (mask >> a & 1):
            raise ValueError("Action outside legal mask")
        yield ns, a, target, scores[:actions], schema, raw, offset, mask


def show(build, spec, row):
    records = list(replay(build, spec, 1))
    if not 0 <= row < len(records):
        raise SystemExit(f"Choose a row from 0 to {len(records)-1}")
    _, selected, slot, scores, schema, raw, start, mask = records[row]
    names = schema["actions"]
    n = len(schema["features"])
    x = struct.unpack_from(f"<{n}f", raw, start + 8)
    z = struct.unpack_from("<256f", raw, start + 8 + 4*n)
    print(f"{spec}  frame={row}  t={z[0]:.3f}s  targets={int(z[5])}  legal={mask.bit_count()}")
    if "buff_maelstrom_weapon_stack" in schema["features"]:
        print("maelstrom_weapon =", int(x[schema["features"].index("buff_maelstrom_weapon_stack")]))
    for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
        if mask >> i & 1:
            print(f"{'>' if i == selected else ' '} {i:2}  {names[i]:24} {scores[i]:8.3f}")
    print(f"action={selected} ({names[selected]})  target_slot={slot}")


def bench(build, keys):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("spec", "calls", "p50_us", "p95_us", "p99_us"))
    combined = []

    def report(name, times):
        times.sort()
        writer.writerow([name, len(times)] + [
            f"{times[math.ceil(q * len(times)) - 1] / 1000:.3f}" for q in (.5, .95, .99)
        ])

    for key in keys:
        times = [r[0] for r in replay(build, key, 128)]
        report(key, times)
        combined.extend(times)
    report("all", combined)


if __name__ == "__main__":
    keys = sorted(json.loads((ROOT / "index.json").read_bytes())["models"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--spec", choices=keys, default="shaman_enhancement")
    parser.add_argument("--row", type=int, default=2)
    parser.add_argument("--bench", action="store_true", help="Time all specs and print CSV")
    args = parser.parse_args()
    if args.bench:
        bench(args.build.resolve(), keys)
    else:
        show(args.build.resolve(), args.spec, args.row)
