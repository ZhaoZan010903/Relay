"""Cumulative, score-free split exclusions for optional future campaigns."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from ..design import check, digest, identity, read, files_at


def parent_files(root: Path, *, dry=False):
    """Only a closed, independently audited campaign can parent a continuation."""
    panel = root / "panel"
    plan = read(panel / "protocol.json")
    check(plan["dry"] == dry, "cannot transfer across rehearsal and production")
    directory = root / ("results" if dry else "archive/run")
    evidence = read(root / "verified.json")
    state = read(directory / "state.json")
    check(
        state["phase"] == "complete"
        and evidence["valid"]
        and evidence["phase"] == "complete"
        and evidence["dry"] == dry
        and state["protocol"] == evidence["protocol"] == digest(panel / "protocol.json"),
        "use a verified, complete parent campaign",
    )
    check(
        identity(files_at(panel / "train")) == plan["splits"]["train"]
        and identity(files_at(panel / "bases")) == plan["base_hash"]
        and digest(panel / "static.json") == plan["static_hash"],
        "parent training inputs changed",
    )
    check(state["test_lock"] == digest(directory / "test.lock.json"), "parent deployment digest")
    check(set(plan["specs"]) == set(evidence["training"]), "incomplete parent roster")
    return panel, plan, directory, state


def manifests(panel, plan):
    """Read only fixture metadata. No score files are consulted."""
    out = {"train": read(panel / "train/manifest.json")["specs"]}
    for name in ("dev", "test"):
        file = panel / (name + ".zip")
        check(digest(file) == plan["splits"][name], "previous fixture archive changed")
        with zipfile.ZipFile(file) as z:
            out[name] = json.loads(z.read("manifest.json"))["specs"]
    return out


def blank():
    return {
        name: []
        for name in (
            "seen_talents",
            "seen_gear",
            "protected_talents",
            "protected_gear",
            "protected_pairs",
            "protected_profiles",
            "protected_vectors",
        )
    }


def update(parent, data):
    """Protect whole held-out configurations and unseen axes across generations."""
    prior = {key: set(value) for key, value in (parent or blank()).items()}
    for split in ("train", "dev", "test"):
        for row in data[split]:
            t, g = row["talent_sha256"], row["gear_sha256"]
            prior["seen_talents"].add(t)
            prior["seen_gear"].add(g)
            if split == "train":
                continue
            prior["protected_profiles"].add(row["profile_sha256"])
            prior["protected_pairs"].add(identity([t, g]))
            prior["protected_vectors"].add(identity(row["static"]))
            if row["kind"] in ("talent", "joint"):
                prior["protected_talents"].add(t)
            if row["kind"] in ("gear", "joint", "low"):
                prior["protected_gear"].add(g)
    return {key: sorted(v) for key, v in prior.items()}


def reject_reuse(data, prior, *, dry=False):
    """Fail on any prior evaluation leak, even through a new filename."""
    for split, items in data.items():
        for row in items:
            t, g = row["talent_sha256"], row["gear_sha256"]
            # Rehearsals only use their fixed training-only slices. They can
            # repeat these diagnostics but never add their rows to training.
            if dry and split != "train":
                continue
            check(
                row["profile_sha256"] not in prior["protected_profiles"]
                and identity([t, g]) not in prior["protected_pairs"]
                and identity(row["static"]) not in prior["protected_vectors"],
                "repeated previous evaluation configuration",
            )
            if split == "train":
                check(
                    t not in prior["protected_talents"] and g not in prior["protected_gear"],
                    "previous holdout axis in training",
                )
            else:
                if row["kind"] in ("talent", "joint"):
                    check(t not in prior["seen_talents"], "previously seen talent in novel group")
                if row["kind"] in ("gear", "joint", "low"):
                    check(g not in prior["seen_gear"], "previously seen gear in novel group")


def exclusions(root: Path, *, dry=False):
    panel, plan, _directory, _state = parent_files(root, dry=dry)
    parts = manifests(panel, plan)
    old = {}
    if "lineage" in plan:
        path = panel / "exclude.json"
        check(digest(path) == plan["lineage"]["exclusions"], "missing ancestor exclusions")
        old = read(path)
    roll = {k: update(old.get(k), {split: p[k] for split, p in parts.items()}) for k in plan["specs"]}
    return roll


def check_ordinal(nonce, ancestors):
    # Reserve 48M blind and 24M development blocks at respective strides
    # 17,500 and 3,000 per nonce. Training starts after the prior ledger.
    check(all(10000 <= abs(nonce - a) for a in ancestors), "seed ranges too close to an earlier round")
