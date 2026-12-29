"""Unpack the exact Colab archives and run only the training-only pilot on Linux."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import time

from ..design import check, read, digest, save
from ..ops.install_node import install
from ..ops.sync_node import poll
from ..verify_run import validate


def test(folder: Path, destination: Path):
    destination.mkdir(exist_ok=False, parents=True, mode=0o700)
    tag = "rehearsal"
    delivery = read(folder / "delivery.json")
    for item in delivery["archives"]:
        for part in item["parts"]:
            src = folder / "payload" / part["name"]
            dest = destination / (tag + "-" + part["name"])
            check(digest(src) == part["sha"], "binary upload mismatch")
            try:
                os.link(src, dest)
            except OSError:
                shutil.copyfile(src, dest)
    result = install(destination, tag, delivery, pilot_only=True, device="cpu")
    check(not result["duplicate"], "unexpected install collision")
    root = destination / tag
    start = time.monotonic()
    last = None
    while True:
        status = poll(root)
        progress = status["progress"]
        stage = status["node"], progress.get("phase")
        if stage != last:
            print("PILOT", *stage, round(time.monotonic() - start, 1), flush=True)
            last = stage
        if status["node"] == "pilot_complete":
            break
        check((status["node"] != "error" and (status["alive"] or time.monotonic() - start < 90)
               and time.monotonic() - start < 1510), "isolated pilot failed, inspect node.log and smoke.log")
        time.sleep(3)
    check(not (root / "run/state.json").exists(), "production started during a local test")
    audit = destination / "verify"
    audit.mkdir()
    os.symlink((root / "pilot").resolve(), audit / "panel", target_is_directory=True)
    os.symlink((root / "smoke").resolve(), audit / "results", target_is_directory=True)
    proof = validate(audit)
    check(proof["valid"] and proof["dry"] and proof["protocol"] == delivery["pilot"],
          "pilot validation failed")
    stamp = dict(production=delivery["protocol"], smoke=proof["protocol"], files=delivery["files"],
                 models=proof["model_count"], games=proof["episodes"], checkpoints=proof["checkpoints"])
    save(destination / "pilot-receipt.json", stamp)
    print("ISOLATED", stamp["models"], stamp["games"], stamp["checkpoints"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    args = argparse.ArgumentParser()
    args.add_argument("folder", type=Path)
    args.add_argument("destination", type=Path)
    opts = args.parse_args()
    test(opts.folder, opts.destination)
