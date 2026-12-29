"""Offline postprocessing for a released campaign. Never submits a Colab job."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess

from .design import read, check, save

BASE = Path(__file__).resolve().parents[2]
DEFAULT_BROWSER = BASE / "build/report-qa-venv/bin/python"


def finish(root, *, browser=DEFAULT_BROWSER, shots=False, webkit=False, force=False):
    """Keep an existing ABI measurement intact on a routine resume."""
    root = root.resolve()
    panel = root / "panel"
    plan = read(panel / "protocol.json")
    if not plan["dry"]:
        control = read(root / "private/session.json")
        check(
            control["phase"] == "released" and control["verdict"] in ("complete", "partial"),
            "finish requires a confirmed release and a terminal receipt",
        )
    from .verify_run import validate
    from .inference.check import check_all
    from .inference.kit import actor_kit
    from .inference.postflight import run_profiles
    from .inference.behavior import analyze
    from .inference.target_audit import verify_targets
    from .inference.roundtrip import check_profiles
    from .mechanics.audit import run as probe_mechanics
    from .mechanics.report import verify_locked
    from .review.report import emit
    from .review.quality import confirm
    from .review.evidence import evidence
    from .review.package import product

    proof = validate(root)
    check(proof["valid"], "audit failed")
    print("AUDITED", proof["model_count"], proof["episodes"], proof["checkpoints"], flush=True)
    dest = root / "review"
    out = root / "release"
    dest.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)

    def needed(path):
        if force or not path.is_file():
            return True
        data = read(path)
        check(
            data["protocol"] == proof["protocol"] and data["dry"] == plan["dry"],
            "incompatible measurement",
        )
        return False

    if needed(dest / "inference.json") or not read(dest / "inference.json").get("ordered_exact"):
        check_all(root, dest)
    if needed(dest / "postflight.json"):
        run_profiles(root, dest)
    if needed(dest / "behavior.json"):
        analyze(root, dest)
    if not plan["dry"] and needed(dest / "target-audit.json"):
        verify_targets(root, dest)
    if needed(dest / "roundtrip.json") or read(dest / "roundtrip.json")["limit"] is not None:
        check_profiles(panel, dest / "roundtrip.json")
    if plan.get("compare_proposal"):
        folder = dest / "mechanics"
        probe_mechanics(root, folder, limit=3 if plan["dry"] else 176,
                        other_anchors=True, sealed=True, resume=not force)
        diagnostic = verify_locked(folder, root)
        print("REPLAY", len(diagnostic["specs"]), "specs",
              sum(r["rows"] for r in diagnostic["specs"].values()), "training characters", flush=True)
    kit = actor_kit(root, out, tracepack=True)
    d = emit(root, dest)
    if browser and Path(browser).exists():
        subprocess.run(
            [
                str(browser),
                "-B",
                str(BASE / "evolution/second/review/print_report.py"),
                str(dest),
                *(["--shots"] if shots else []),
                *(["--webkit"] if webkit else []),
            ],
            check=True,
            cwd=BASE,
        )
    q = confirm(root, out)
    ev = evidence(root, out)
    shipped = product(root, out, d, q, ev, kit)
    save(out / "delivery-audit.json", shipped)
    print("RELEASE", out, shipped["protocol"], len(shipped["files"]), "artifacts", flush=True)
    return shipped


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--browser", type=Path, default=DEFAULT_BROWSER)
    cli.add_argument("--shots", action="store_true")
    cli.add_argument("--webkit", action="store_true")
    cli.add_argument(
        "--force", action="store_true", help="Re-run Linux-only integration checks and measurements"
    )
    a = cli.parse_args()
    with (a.root / ".postprocess").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finish(a.root, shots=a.shots, webkit=a.webkit, browser=a.browser, force=a.force)
