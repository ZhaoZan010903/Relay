"""Recompute the complete split contract from published files, without combat."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from evolution.arena.profiles import check, read
from rotation_lab.scenarios import plain_fields

from .build_probe import WORK, sha
from .common import SPLITS, fingerprint
from .features import encode
from .talents import active, omnium


def verify(path):
    audit = read(path / "audit.json")
    schema = read(path / "schema.json")
    roster = read(path / "roster.json")
    keys = {k for k, r in roster["specs"].items() if r["supported"]}
    check(
        roster["role_counts"] == {"dps": 27, "tank": 6, "healer": 7} and len(keys) == 27,
        "role coverage",
    )
    seen = set()
    observed_items = set()
    train = {k: {f: set() for f in ("talent_sha256", "gear_sha256")} for k in keys}
    earlier = {k: {f: set() for f in ("talent_sha256", "gear_sha256")} for k in keys}
    for split in SPLITS:
        manifest = path / split / "manifest.json"
        check(sha(manifest) == audit["manifests"][split], ("manifest", split))
        data = read(manifest)
        check(
            data["width"] == schema["width"] == audit["width"] and set(data["specs"]) == keys,
            "manifest",
        )
        items = set()
        for key, rows in data["specs"].items():
            folder = path / split / key
            allies = roster["specs"][key]["allies"]
            check({p.name: sha(p) for p in folder.glob("MID2_*.simc")} == allies, "unexpected team")
            from ..design import extra_characters
            extra = audit.get("extra_characters", {}).get(key, 0)
            check(extra in (0, extra_characters(key)), "unexpected Sobol count")
            check(len(rows) == {"train": 48 + extra, "dev": 12, "test": 24}[split], "incomplete panel")
            check(
                Counter(r["hero"] for r in rows) == {0: len(rows) // 2, 1: len(rows) // 2},
                "hero balance",
            )
            for r in rows:
                check(r["profile"] == key + "/" + r["id"] + ".simc", "profile path")
                file = path / split / r["profile"]
                check(sha(file) == r["profile_sha256"], file)
                text = file.read_text()
                fields = plain_fields(text)
                check(fields["override.bloodlust"] == "0" and fields["talents"] == r["talents"], file)
                check(
                    {str(i): v for i, v in active(key, r["talents"], r["hero_id"]).items()}
                    == r["ranks"],
                    file,
                )
                check({str(i): v for i, v in omnium(text).items()} == r["omnium"], file)
                check(fingerprint(r["ranks"]) == r["talent_sha256"], file)
                check(
                    fingerprint([r["items"], r["gear"], r["sets"], r["effects"]]) == r["gear_sha256"],
                    file,
                )
                v, contract = encode(key, r)
                check(all(schema[f] == val for f, val in contract.items()) and v == r["static"], file)
                check((r["ilvl"] < audit["minimum"]) == (split == "test" and r["kind"] == "low"), file)
                ids = {item["id"] for item in r["items"].values()}
                items.update(ids)
                if r["kind"] in ("gear", "joint"):
                    check(bool(ids - observed_items), ("no held item", file))
                effective = (key, r["talent_sha256"], r["gear_sha256"])
                check(effective not in seen, ("repeated configuration", file))
                seen.add(effective)
                for field, novel in (
                    ("talent_sha256", ("talent", "joint")),
                    ("gear_sha256", ("gear", "joint", "low")),
                ):
                    if split == "train":
                        train[key][field].add(r[field])
                    elif r["kind"] in novel:
                        check(r[field] not in earlier[key][field], ("holdout overlap", file))
                    else:
                        check(r[field] in train[key][field], ("missing control", file))
            for field in earlier[key]:
                earlier[key][field].update(r[field] for r in rows)
        observed_items.update(items)
    print(
        len(seen),
        "unique profiles;",
        len(observed_items),
        "equipped DBC IDs;",
        schema["width"],
        "features",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, default=WORK / "pack")
    verify(p.parse_args().pack)
