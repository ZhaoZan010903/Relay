"""Secondary descriptive estimates for a locked policy, never used for selection."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import t

from ..design import check, read
from ..evaluation import read_results
from ..scores import aggregate
from .data import avg
from .capacity import estimate
from .domains import groups


def ratio_summary(b, newer, prior):
    """Paired mean difference vs the prior as a share of the native score.

    The numerator uses paired seeds. An old policy may be exactly identical
    on a small test panel, particularly for a heavily damped residual.
    """
    scale = float(b.mean())
    e = newer - prior
    delta = float(e.mean() / scale)
    return {
        "gain": delta,
        "var": float((e - b * delta).var(ddof=1) / (b.size * scale**2)),
        "n": b.size,
        "changed": int(np.count_nonzero(e)),
        "wins": int((e > 0).sum()),
    }


def merge_ratios(rows):
    if not rows:
        return None
    v = sum(r["var"] for r in rows)
    b = sum((r["var"] ** 2) / (r["n"] - 1) for r in rows)
    d = avg([r["gain"] for r in rows])
    w = float(t.isf(0.025, v * v / b) * np.sqrt(v) / len(rows)) if b > 0 else 0.0
    return {
        "mean": d,
        "ci95": [d - w, d + w],
        "cells": len(rows),
        "pairs": sum(r["n"] for r in rows),
        "changed": sum(r["changed"] for r in rows),
        "wins": sum(r["wins"] for r in rows),
    }


def stratify(cells):
    """Marginal subgroups. These are not balanced factorial treatment effects."""
    masks = [
        ("单目标", lambda s: not s["waves"] and s["n"] == 1),
        *(
            (f"{n} 目标", lambda s, n=n: not s["waves"] and s["n"] == n)
            for n in (2, 3, 5, 8)
        ),
        ("动态增援", lambda s: bool(s["waves"])),
        ("正常起手", lambda s: not s["takeover"]),
        ("中途接管", lambda s: bool(s["takeover"])),
        *((f"{n} 秒", lambda s, n=n: s["seconds"] == n) for n in (90, 180, 300)),
        ("嗜血覆盖关闭", lambda s: s["lust"] < 0),
        ("开场嗜血", lambda s: s["lust"] == 0),
        ("延后嗜血", lambda s: s["lust"] > 0),
        ("禁用药水", lambda s: s["potion"] is False),
        ("允许药水", lambda s: s["potion"] is True),
        ("原配药水", lambda s: s["potion"] is None),
    ]
    result = []
    for label, mask in masks:
        part = [r for r in cells if mask(r["scene"])]
        if not part:
            continue
        rec = aggregate(part)
        result.append(
            dict(
                rec,
                label=label,
                v1=avg([r["gains"]["v1"] for r in part]),
                suffix=avg([r["metrics"].get("suffix_gain") for r in part]),
            )
        )
    return result


def extras_compare(specs):
    before = {(s["key"], c["cid"]): c for s in specs for c in s["cases"]}
    part = [(before[s["key"], r["cid"]], r) for s in specs for r in s["extras"]]
    if not part:
        return None
    return {
        "n": len(part),
        "primary": aggregate([a for a, b in part]),
        "confirm": aggregate([b for a, b in part]),
        "signs": sum(bool(np.sign(r["gain"]) == np.sign(a["gain"])) for a, r in part),
    }


def within_scene(scores, meta):
    """Observed associations within the same configuration. No cross-arm trajectory matching."""
    baseline, policy = (scores[k].reshape(-1) for k in ("native", "v2"))
    stats = meta["v2"].reshape(-1)
    check(
        len(stats) == len(policy) == len(baseline)
        and len(stats) >= 4
        and (baseline > 0).all(),
        "insufficient paired observations",
    )
    relative = policy / baseline - 1

    def group(idx):
        m = stats[idx]
        lost, earned = m["overflow"].sum(0), m["gained"].sum(0)
        waste = [float(x / t) if t > 0 else None for x, t in zip(lost, lost + earned)]
        return dict(
            pairs=len(idx),
            nonwait=float(m["actions"].mean()),
            waits=float(m["waits"].mean()),
            forced=float(m["forced"].mean()),
            native=float(baseline[idx].mean()),
            v2=float(policy[idx].mean()),
            waste=waste,
            gain=float(policy[idx].mean() / baseline[idx].mean() - 1),
        )

    q = np.array_split(np.argsort(relative, kind="stable"), 4)
    return dict(
        pairs=len(stats),
        wins=int((relative > 0).sum()),
        lower=group(q[0]),
        upper=group(q[-1]),
        gain=float(policy.mean() / baseline.mean() - 1),
    )


def diagnose(root, data):
    check(data["proof"]["valid"], "must verify results before diagnostics")
    run = root / ("results" if data["proof"]["dry"] else "archive/run")
    state = read(run / "state.json")
    check(state["phase"] in ("complete", "partial"), "results still active")
    registry = {
        (record["key"], c["cid"]): c
        for record in data["specs"].values()
        for c in record["cases"]
    }
    worst = {r["key"]: r["worst"] for r in data["specs"].values()}
    for r in data["specs"].values():
        r["worst_replay"] = {}
    for entry, scores, meta in read_results(run, state, "test", allow_partial=True):
        c = registry[entry["key"], entry["scene"]["cid"]]
        if c["cid"] == worst[entry["key"]]:
            data["specs"][entry["key"]]["worst_replay"]["test"] = within_scene(
                scores, meta
            )
        c["comparisons"] = {}
        for name in ("v1", "previous", "no_history", "no_config", "no_mechanics", "no_targets"):
            if name in scores:
                c["comparisons"][name] = ratio_summary(
                    scores["native"], scores["v2"], scores[name]
                )
        if "proposal" in scores:
            c["comparisons"]["proposal"] = ratio_summary(
                scores["native"], scores["proposal"], scores["previous"])
        c["wins"] = int((scores["v2"] > scores["native"]).sum())
        c["unchanged"] = int((scores["v2"] == scores["native"]).sum())
        c["segments"] = len(entry["calls"])
        c["nominal_retest"] = 3 * max(c["required_n"], 200)
        c["nominal_missing"] = max(0, c["nominal_retest"] - c["pairs"])
        if entry["scene"]["takeover"]:
            z = meta["v2"]["takeover_time"]
            c["actual_switch"] = {
                "min": float(z.min()),
                "mean": float(z.mean()),
                "max": float(z.max()),
            }
    if state.get("extra_done", 0):
        for entry, scores, meta in read_results(
            run, state, "extra", allow_partial=True
        ):
            if entry["scene"]["cid"] == worst[entry["key"]]:
                data["specs"][entry["key"]]["worst_replay"]["extra"] = within_scene(
                    scores, meta
                )
    for s in data["specs"].values():
        check(
            abs(s["all"]["worst"] - s["worst_replay"]["test"]["gain"]) < 1e-10,
            "worst primary cell",
        )
        if "extra" in s["worst_replay"]:
            repeat = next(r for r in s["extras"] if r["cid"] == s["worst"])
            check(
                abs(repeat["gain"] - s["worst_replay"]["extra"]["gain"]) < 1e-10,
                "worst replication cell",
            )
        cells = s["cases"]
        s["strata"] = stratify(cells)
        s["by_domain"] = groups(cells)
        s["paired_prior"] = merge_ratios([c["comparisons"]["v1"] for c in cells])
        for arm in ("previous", "proposal", "no_targets"):
            s["paired_" + arm] = merge_ratios([
                c["comparisons"][arm] for c in cells if arm in c["comparisons"]])
        if s["paired_previous"]:
            check(abs(s["all"]["gain"] - s["previous"] - s["paired_previous"]["mean"]) < 1e-9,
                  "parent comparison mismatch")
        if s["paired_proposal"]:
            check(abs(s["proposal"] - s["previous"] - s["paired_proposal"]["mean"]) < 1e-9,
                  "candidate comparison mismatch")
        check(
            abs(s["change"] - s["paired_prior"]["mean"]) < 1e-9,
            "paired diagnostic mismatch",
        )
        s["resource_waste"] = {}
        for role in ("v1", "v2"):
            values = [c["metrics"][role] for c in cells]
            gains = np.array([r["gain"] for r in values], float).sum(axis=0)
            losses = np.array([r["overflow"] for r in values], float).sum(axis=0)
            s["resource_waste"][role] = {
                name: float(losses[i] / (gains[i] + losses[i]))
                if gains[i] + losses[i] > 0
                else None
                for i, name in enumerate(s["configs"]["resources"][: len(gains)])
            }
        s["reason_counts"] = dict(Counter(tag for c in cells for tag in c["reasons"]))
        s["retest_pairs"] = sum(c["nominal_retest"] for c in cells)
        s["timing"] = {}
        for role in ("v1", "v2"):
            raw = [c["metrics"][role] for c in cells]
            n = sum(r["infer"] for r in raw)
            s["timing"][role] = {
                "n": n,
                "us": sum(r["ns"] for r in raw) / n / 1e3 if n else None,
            }
        s["latency_us"] = s["timing"]["v2"]["us"]
        s["switch_panel"] = [c["cid"] for c in cells if c["scene"]["takeover"]]
        s["groups_by_hero"] = {
            name: aggregate([c for c in cells if c["hero_name"] == name])
            for name in s["configs"]["heroes"]
        }
    for tag, cohort in data["class_averages"].items():
        selected = [
            s
            for s in data["specs"].values()
            if tag == "all"
            or (tag == "team" and s["team"])
            or (tag == "main" and not s["experimental"] and not s["team"])
            or (tag == "actor" and not s["team"])
        ]
        check(len(selected) == cohort["count"], "cohort mismatch")
        cells = [c for s in selected for c in s["cases"]]
        cohort["paired"] = {
            k: merge_ratios(
                [c["comparisons"][k] for c in cells if k in c["comparisons"]]
            )
            for k in ("v1", "previous", "proposal", "no_history", "no_config", "no_mechanics", "no_targets")
        }
        cohort["retained"] = sum(s["retained"] for s in selected)
        for field in ("previous", "proposal"):
            cohort[field] = avg([s[field] for s in selected])
        cohort["beat_parent"] = sum(s["previous"] is not None and
                                    s["all"]["gain"] > s["previous"] + 1e-10 for s in selected)
        cohort["strata"] = stratify(cells)
        cohort["by_domain"] = groups(cells)
        cohort["retest_pairs"] = sum(s["retest_pairs"] for s in selected)
        cohort["retest_gap"] = sum(c["nominal_missing"] for c in cells)
        cohort["suffix"] = avg([c["metrics"].get("suffix_gain") for c in cells])
        cohort["replication"] = extras_compare(selected)
        cohort["initial_guard"] = sum(s["guard"] for s in selected)
        cohort["dev_sources"] = dict(Counter(s["selection"] for s in selected))
        cohort["latency"] = {}
        for role in ("v1", "v2"):
            times = [c["metrics"][role] for c in cells]
            n = sum(w["infer"] for w in times)
            cohort["latency"][role] = {
                "n": n,
                "us": sum(w["ns"] for w in times) / n / 1e3 if n else None,
            }
        cohort["training"] = {
            field: sum(s["training"][field] for s in selected)
            for field in (
                "games",
                "ppo",
                "steps",
                "teacher",
                "dagger",
                "promotion",
                "contexts",
                "active_contexts",
            )
        }
        cohort["games"] = {
            field: sum(s["games"].get(field, 0) for s in selected)
            for field in ("dev", "test", "extra")
        }
    allc = data["class_averages"]["all"]
    check(
        allc["training"]["games"] + sum(allc["games"].values())
        == data["proof"]["episodes"],
        "training, tests and diagnostics must partition all scored episodes",
    )
    if data["third"]:
        from .mechanisms import inspect

        inspect(root, run, state, data)
        if data.get("has_proposal") and (root / "review/mechanics/summary.json").exists():
            from ..mechanics.report import verify_locked
            from ..mechanics.summary import SPECIALIZED
            observations = verify_locked(root / "review/mechanics", root)
            data["character_replay"] = {
                "profiles": sum(r["rows"] for r in observations["specs"].values()),
                "seconds": observations["seconds"],
                "specs": {k: observations["specs"][k] for k in SPECIALIZED if k in observations["specs"]},
            }
    return estimate(root, run, state, data)
