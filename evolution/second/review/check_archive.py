"""Entry point for the exported offline evidence bundle. Needs NumPy and SciPy."""

from __future__ import annotations
from pathlib import Path
import json
import hashlib
import math
import sys


def match(actual, expected, path="audit"):
    """Check every entry, tolerating library-level roundoff in derived floats."""
    if (
        isinstance(expected, dict)
        and isinstance(actual, dict)
        and expected.keys() == actual.keys()
    ):
        for key in expected:
            match(actual[key], expected[key], f"{path}.{key}")
        return
    if (
        isinstance(expected, list)
        and isinstance(actual, list)
        and len(expected) == len(actual)
    ):
        for i, v in enumerate(expected):
            match(actual[i], v, f"{path}[{i}]")
        return
    if isinstance(expected, float):
        if isinstance(actual, float) and math.isclose(
            actual, expected, rel_tol=1e-9, abs_tol=1e-10
        ):
            return
    elif type(actual) is type(expected) and expected == actual:
        return
    raise ValueError(f"inconsistent summary at {path}")


def main():
    folder = Path(__file__).resolve().parent
    listed = (folder / "SHA256SUMS").read_text().splitlines()
    unique = set()
    for line in listed:
        expected, relative = line.split("  ", 1)
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or relative in unique:
            raise ValueError("invalid archive path")
        unique.add(relative)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"changed evidence in {relative}")
    sys.path.insert(0, str(folder))
    from evolution.second.verify_run import validate

    result = validate(folder / "campaign", write=False)
    expected = json.loads((folder / "campaign/verified.json").read_bytes())
    match(json.loads(json.dumps(result, allow_nan=False)), expected)
    plan = json.loads((folder / "campaign/panel/protocol.json").read_bytes())
    location = folder / "checks/bridge"
    proof = json.loads((location / "verification.json").read_bytes())
    for k, digest in plan["engines"].items():
        match(proof["binaries"][k], digest, "bridge." + k)
    for k, digest in proof["audits"].items():
        match(
            hashlib.sha256((location / (k + ".json")).read_bytes()).hexdigest(),
            digest,
            k,
        )
    for field in ("native", "prefix", "expert_isolation", "probe_isolation"):
        match(proof["verified_" + field], True, "bridge." + field)
    if proof.get("observer_sha256"):
        observer = (location / "observer.json").read_bytes()
        match(
            hashlib.sha256(observer).hexdigest(), proof["observer_sha256"], "observer"
        )
        match(json.loads(observer), proof["observer"], "observer")
    if plan.get("compare_proposal"):
        from evolution.second.mechanics.report import verify_locked

        report = verify_locked(folder / "checks/training-probes", folder / "campaign")
        print(
            "Mechanism replay",
            len(report["specs"]),
            "specs",
            sum(r["rows"] for r in report["specs"].values()),
            "training characters",
        )
    print(
        "Verified",
        len(listed),
        "files",
        result["model_count"],
        "models",
        result["episodes"],
        "scored episodes",
        result["seed_blocks"],
        "disjoint seed blocks",
        result["protocol"],
    )
    print(
        "TRAIN-only QA bundle"
        if result["dry"]
        else "Independent audit of locked models and paired results"
    )


if __name__ == "__main__":
    main()
