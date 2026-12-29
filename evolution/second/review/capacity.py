"""Local post-freeze wall/CPU planning and deployed-model checks."""

from __future__ import annotations
import numpy as np
from ..design import check, digest, read


def test_costs(run, state, split="test"):
    """Use wait4 times per batch. Do not depend on raw container CPU counters."""
    lock = run / (split + ".lock.json")
    check(
        digest(lock) == state[split + "_lock"]
        and state["phase"] in ("complete", "partial"),
        "matrix not closed",
    )
    rows = read(lock)["entries"]
    observed = {}
    offset = 0
    for part in state[split + "_receipts"]:
        p = run / part["path"]
        check(
            digest(p) == part["sha"] and offset == part["begin"], "measurement receipt"
        )
        with np.load(p, allow_pickle=False) as a:
            for r in rows[offset : part["end"]]:
                times = a[str(offset) + "_cpu"]
                check(
                    r["id"] == offset
                    and times.shape == (len(r["seeds"]), len(r["calls"]))
                    and np.isfinite(times).all()
                    and (times >= 0).all(),
                    "simulation times",
                )
                columns = [r["index"][r["arms"].index(x)] for x in ("native", "v2")]
                check(len(set(columns)) == 2, "reference and policy shared a call")
                k = (r["key"], r["scene"]["cid"])
                check(k not in observed, "duplicated cell")
                observed[k] = dict(
                    jobs=times.size,
                    all_cpu=float(times.sum()),
                    pair_cpu=float(times[:, columns].sum()),
                    n=r["n"],
                    pairs=r["n"] * len(r["seeds"]),
                )
                offset += 1
    check(offset == state[split + "_done"], "missed CPU observations")
    return observed


def estimate(root, run, state, data):
    observed = test_costs(run, state)
    repeated = test_costs(run, state, "extra") if state.get("extra_done", 0) > 0 else {}
    actual = data["cpu"]["sim_cores"]
    check(actual > 0, "unmeasured simulation cost")
    for s in data["specs"].values():
        split = {}
        for c in s["cases"]:
            t = observed.pop((s["key"], c["cid"]))
            check(t["pairs"] == c["pairs"], "paired timing")
            t["pair_ms"] = t["pair_cpu"] / t["pairs"] * 1e3
            mode = "takeover" if c["scene"]["takeover"] else "normal"
            split.setdefault(mode, []).append(t)
            c["cost"] = t
        s["cost"] = {}
        for mode, times in split.items():
            t = {
                field: sum(x[field] for x in times)
                for field in ("jobs", "all_cpu", "pair_cpu", "pairs")
            }
            t["cells"] = len(times)
            t["pair_ms"] = t["pair_cpu"] / t["pairs"] * 1000
            t["required_pairs"] = t["cells"] * 3 * max(int(s["required"]), 200)
            t["censored"] = s["required"] >= 5_000_001
            t["cpu_h"] = t["pair_ms"] * t["required_pairs"] / 3_600_000
            t["wall_h"] = t["cpu_h"] / actual
            s["cost"][mode] = t
        s["replication_cpu"] = sum(
            v["all_cpu"] for (key, _), v in repeated.items() if key == s["key"]
        )
        if "test_cpu" in s["counts"]:
            check(
                abs(
                    sum(t["all_cpu"] for t in s["cost"].values())
                    + s["replication_cpu"]
                    - s["counts"]["test_cpu"]
                )
                < 0.001,
                "mismatched CPU ledger " + s["key"],
            )
    check(not observed, "unused timing cells")
    data["project"] = {}
    for mode in ("normal", "takeover", "both"):
        times = [
            t
            for s in data["specs"].values()
            for group, t in s["cost"].items()
            if group == mode or mode == "both"
        ]
        t = {
            field: sum(x[field] for x in times)
            for field in (
                "cells",
                "pair_cpu",
                "all_cpu",
                "jobs",
                "pairs",
                "required_pairs",
                "cpu_h",
                "wall_h",
                "censored",
            )
        }
        t["pair_ms"] = t["pair_cpu"] * 1000 / t["pairs"] if times else None
        data["project"][mode] = t
    check(
        data["project"]["both"]["required_pairs"]
        == data["class_averages"]["all"]["retest_pairs"],
        "mismatched minimum",
    )
    for name, path in [
        ("inference", root / "review/inference.json"),
        ("kit", root / "release/cpp20.json"),
        ("roundtrip", root / "review/roundtrip.json"),
        ("postflight", root / "review/postflight.json"),
        ("behavior", root / "review/behavior.json"),
        ("target_audit", root / "review/target-audit.json"),
    ]:
        if not path.exists():
            continue
        q = read(path)
        check(
            q["protocol"] == state["protocol"] and q["dry"] == data["proof"]["dry"],
            "campaign mismatch",
        )
        if name == "inference":
            check(set(q["records"]) == set(data["specs"]), "C++ model inventory")
            for k, r in q["records"].items():
                check(
                    r["network"] == digest(run / "actors" / (k + ".relay"))
                    and r["spec"] == k,
                    "C++ validation digest",
                )
        elif name == "roundtrip":
            check(
                q["manifest"] == digest(root / "panel/train/manifest.json")
                and set(q["specs"]) == set(data["specs"])
                and q["split"] == "train"
                and q["mismatch"] == 0,
                "profile roundtrip",
            )
        elif name == "postflight":
            check(
                set(q["openings"]) == set(q["takeovers"]) == set(data["specs"])
                and all(
                    v["prefix_equal"]
                    and v["policy"] == digest(run / "actors" / (k + ".relay"))
                    for k, v in q["takeovers"].items()
                ),
                "postflight ledger",
            )
        elif name == "target_audit":
            check(
                set(q["specs"]) == set(data["specs"])
                and q["split"] == "train"
                and q["parity"],
                "target replay",
            )
            for k, item in q["specs"].items():
                check(
                    len(item["examples"]) == (2 if item["target_slots"] else 0),
                    "hero coverage",
                )
                for row in item["examples"]:
                    path = root / "panel/train" / k / (row["profile"] + ".simc")
                    check(
                        digest(path) == row["digest"]
                        and row["legal_switch"] <= row["secondary"]
                        and sum(row["actions"].values()) == row["secondary"],
                        "target events",
                    )
        elif name == "behavior":
            check(set(q["records"]) == set(data["specs"]), "incomplete stress replay")
            for k, records in q["records"].items():
                expected = digest(run / "actors" / (k + ".relay"))
                check(
                    records
                    and all(
                        r["actor"] == expected
                        and r["profile"] in state["specs"][k]["scout"]
                        for r in records
                    ),
                    "non-training stress input",
                )
        else:
            check(
                set(q["ctest"]) == set(data["specs"])
                and digest(path.parent / q["file"]) == q["sha256"],
                "C++ kit checksum",
            )
        data[name] = q
    return data
