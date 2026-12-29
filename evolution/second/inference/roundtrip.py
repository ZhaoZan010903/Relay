"""TRAIN-only profile importer QA. No rewards or development or blind scores are read."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from ..design import check, digest, read, save
from ..sampling.encode_profile import WORK, batch_converter


def check_profiles(panel, dest, limit=None):
    plan = read(panel / "protocol.json")
    check(
        digest(panel / "protocol.json") == (panel / "protocol.sha256").read_text().strip(),
        "experiment plan digest",
    )
    sig = digest(panel / "train/manifest.json")
    specs = read(panel / "train/manifest.json")["specs"]
    check(set(specs) == set(plan["specs"]), "profile coverage")
    evidence = {}
    with batch_converter() as convert:
        for key, rows in sorted(specs.items()):
            groups = Counter()
            for row in rows[:limit]:
                profile = panel / "train" / key / (row["id"] + ".simc")
                check(digest(profile) == row["profile_sha256"], "source bytes")
                with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                    root = convert(
                        profile, Path(tmp) / "output", fixed_team=key == "evoker_augmentation"
                    )
                    meta = read(root / "metadata.json")
                    check(
                        meta["spec"] == key and meta["schema_sha256"] == plan["static_hash"],
                        "static schema",
                    )
                    for k in ("talent_sha256", "gear_sha256"):
                        check(meta[k] == row[k], f"mismatched {k} {key} {row['id']}")
                    values = np.fromfile(root / "static.f32", dtype="<f4")
                    original = np.asarray(row["static"], "<f4")
                    check(
                        np.array_equal(values, original)
                        and np.isfinite(values).all()
                        and len(values) == 656,
                        f"static data changed {key} {row['id']}",
                    )
                    check(
                        digest(root / "static.f32") == digest(profile.with_suffix(".f32")),
                        "compiled bytes",
                    )
                    groups[row["kind"]] += 1
            evidence[key] = dict(n=sum(groups.values()), kinds=dict(groups))
            print(key, evidence[key]["n"], flush=True)
    check(sig == digest(panel / "train/manifest.json"), "manifest changed")
    total = sum(r["n"] for r in evidence.values())
    proof = dict(
        protocol=digest(panel / "protocol.json"),
        manifest=sig,
        dry=plan["dry"],
        n=total,
        dimension=plan["features"],
        mismatch=0,
        split="train",
        specs=evidence,
        limit=limit,
        engine=digest(WORK / "inspect"),
    )
    save(dest, proof)
    print("Passed", total, "profiles,", total * plan["features"], "float32 values")
    return proof


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    arg.add_argument("--limit", type=int)
    arg.add_argument("--out", type=Path)
    a = arg.parse_args()
    check_profiles(a.root / "panel", a.out or a.root / "review/roundtrip.json", a.limit)
