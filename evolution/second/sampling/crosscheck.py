"""Cross-check each S1 anchor using the unmodified command-line simulator's save mode."""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

from evolution.arena.profiles import check, read
from rotation_lab.scenarios import plain_fields

from .build_probe import BASE, WORK, sha
from .common import write
from .probe import ATTRS, RATINGS


def crosscheck(path):
    exe = BASE / "simc-upstream"
    check(
        sha(exe) == "90a170630f5f3ca1a4277b2b517f51d8324fb645c16c0a13cd3ee35b53902be1", "upstream hash"
    )
    manifest = path / "train/manifest.json"
    results = {}
    for key, rows in read(manifest)["specs"].items():
        anchor = rows[0]
        file = (path / "train" / anchor["profile"]).resolve()
        check(anchor["kind"] == "s1" and sha(file) == anchor["profile_sha256"], key)
        args = [exe, file, "save=s1.simc"]
        if key == "evoker_augmentation":
            for ally in ("Rogue_Subtlety", "Warrior_Fury", "Mage_Frost", "Hunter_Beast_Mastery"):
                args.append(file.with_name(f"MID2_{ally}.simc"))
        args.extend(["threads=1", "iterations=1", "max_time=1", "seed=892513", "override.bloodlust=0"])
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            subprocess.run(
                args,
                cwd=temp,
                env={"PATH": os.defpath, "LANG": "C"},
                timeout=60,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )
            text = (Path(temp) / "s1.simc").read_text()
        check(plain_fields(text)["talents"] == anchor["talents"], key)
        saved = dict(re.findall(r"^# gear_(\w+)=([0-9.]+)$", text, re.MULTILINE))
        check(abs(float(saved["ilvl"]) - anchor["ilvl"]) < 0.006, (key, "ilevel", saved))
        for attr in (*ATTRS, *RATINGS, "stamina", "armor"):
            check(float(saved.get(attr, 0)) == anchor["gear"][attr], (key, attr, saved, anchor["gear"]))
        results[key] = {"profile_sha256": sha(file), "gear": saved}
        print("Matched S1", key, flush=True)
    write(path / "s1.audit.json", {"binary": sha(exe), "manifest": sha(manifest), "profiles": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, default=WORK / "pack")
    crosscheck(p.parse_args().pack)
