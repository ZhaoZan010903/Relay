"""Build audited review inputs only after the blind transaction closes."""

from __future__ import annotations

import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from rotation_lab.catalogue import EXTRA, NAMES

from ..design import check, identity, read, third
from ..scores import aggregate
from ..verify_run import validate
from .domains import episodes as coverage

ROOT = Path(__file__).resolve().parents[3]
GROUPS = {
    "talent": "未见天赋",
    "gear": "未见装备",
    "joint": "天赋与装备均未见",
    "low": "低装等外推",
}
STAGES = {
    "boot": "起手模仿与基准测量",
    "generalize": "配置泛化与 DAgger",
    "select": "初选与回归面板",
    "evolve": "PPO 与进化搜索",
    "freeze_dev": "封存候选",
    "dev": "开发验证",
    "freeze_test": "冻结最终权重",
    "test": "独立盲测",
    "extra": "补充复测",
    "publish": "汇总导出",
    "complete": "结束",
}
SOURCES = {
    "previous": "上一轮封存策略",
    "s1": "初始模仿",
    "bc": "多配置模仿与 DAgger",
    "damped": "保守更新",
    "leader": "训练期优胜权重",
}
REASONS = {
    "exploratory": "非正式场景",
    "size": "批内样本不足",
    "power": "未达计划每批对数",
    "effect": "增益未达 0.5%",
    "replication": "未在三批中均为正",
    "lower_bound": "校正下界不为正",
}
PROMOTION = {
    "screen": "初筛未达复核条件",
    "nonpositive_confirm": "复核收益非正",
    "confirm_regression": "复核中有显著退化场景",
    "noisy": "复核增幅相对误差过小",
    "few_changes": "有效变化不足三对",
    "confirm_tail": "复核综合评分未改善",
    "retained": "固定面板均值或评分未提升",
    "guard_p20": "固定面板 P20 退化",
    "guard_min": "固定面板最差场景退化",
    "promoted": "通过训练复核并采纳",
}
CLASS_COLORS = {
    "death_knight": "#9b2b45",
    "mage": "#1581a8",
    "hunter": "#647b2c",
    "monk": "#08775e",
    "warrior": "#93642e",
    "priest": "#687388",
    "paladin": "#ad407f",
    "shaman": "#1756b8",
    "warlock": "#7654b7",
    "evoker": "#18776d",
    "rogue": "#987a0a",
    "druid": "#bf561a",
    "demon_hunter": "#8b43ad",
}


def color(k):
    return next(v for name, v in CLASS_COLORS.items() if k.startswith(name + "_"))


def group_name(kind):
    return GROUPS.get(kind, "流程演练")


def fight_label(scene):
    wave = scene["waves"]
    cap = scene["n"]
    sequence = "→".join([str(cap)] + [str(x) for w in wave for x in (cap + w[2], cap)])
    return f"{sequence} 目标 · {scene['seconds']} 秒" + (
        f" · {scene['takeover']} 秒接管" if scene["takeover"] else ""
    )


def avg(vals):
    data = [v for v in vals if v is not None and math.isfinite(v)]
    return sum(data) / len(data) if data else None


def resource_summary(rows):
    result = {}
    for tag in ("all", *STAGES):
        sample = [v for v in rows if tag == "all" or v["phase"] == tag]
        if not sample:
            continue
        info = {}
        # The cgroup visible to some notebook runtimes excludes the C++
        # subprocesses. Never present the cgroup counter as worker usage.
        for f in (
            "gpu_pct",
            "vram_mib",
            "total_mib",
            "watts",
            "maxrss_kib",
            "free_gib",
        ):
            readings = [r[f] for r in sample if f in r]
            if readings:
                info[f] = {
                    "n": len(readings),
                    "mean": avg(readings),
                    "p95": float(np.quantile(readings, 0.95)),
                    "max": max(readings),
                    "min": min(readings),
                }
        result[tag] = info
    return result


def read_intervals(root):
    """Independent Linux-side observations. Do not expose raw RPC state."""
    path = root / "monitor.jsonl"
    intervals = []
    prev = None
    if not path.is_file():
        return intervals
    for line in path.read_text().splitlines():
        row = json.loads(line)
        sample = row.get("sample")
        if (
            not sample
            or row.get("session_phase") != "run"
            or not sample.get("processes")
        ):
            prev = None
            continue
        workers = row["device"]["workers"]
        stamp = row["stamp"]
        cpu = sample["cpu_seconds"]
        elapsed = row["meter"].get("s")
        if prev and prev[0] == workers and elapsed is not None:
            seconds = stamp - prev[1]
            consumed = cpu - prev[2]
            if 10 < seconds < 900 and consumed >= 0:
                intervals.append(
                    {
                        "end": elapsed,
                        "duration": seconds,
                        "cores": workers,
                        "processes": sample["processes"],
                        "cpu": consumed,
                        "missed": sample["missed"],
                        "fraction": consumed / seconds / workers,
                    }
                )
        prev = workers, stamp, cpu
    return intervals


def account_capacity(root, state):
    changes = state["hardware"]
    stamps = [hw["start_s"] for hw in changes] + [state["elapsed"]]
    available = sum(
        hw["workers"] * (stamps[i + 1] - stamps[i]) for i, hw in enumerate(changes)
    )
    samples = read_intervals(root)
    cpu_time = state["counts"]["sim_cpu"]
    active_seconds = sum(r["duration"] for r in samples)
    return {
        "sim_cpu": cpu_time,
        "available": available,
        "sim_share": cpu_time / available,
        "sim_cores": cpu_time / state["elapsed"],
        "fit_overlap": state.get("fit_overlap"),
        "intervals": samples,
        "measured_seconds": active_seconds,
        "tree_share": (
            sum(r["cpu"] for r in samples)
            / sum(r["duration"] * r["cores"] for r in samples)
            if active_seconds
            else None
        ),
    }


def scene_stats(rows):
    """Describe visited conditions, not a claim of exhaustive generalization."""
    return {
        "profiles": len(rows),
        "signatures": len({identity(r) for r in rows}),
        "targets": sorted({r["n"] for r in rows}),
        "durations": sorted({r["seconds"] for r in rows}),
        "lags": sorted({r["lag"] for r in rows}),
        "switches": sum(bool(r["takeover"]) for r in rows),
        "waves": sum(bool(r["waves"]) for r in rows),
        "lust": dict(
            Counter(
                "off" if r["lust"] < 0 else "start" if not r["lust"] else "later"
                for r in rows
            )
        ),
        "potion": dict(
            Counter(
                "default" if r["potion"] is None else "on" if r["potion"] else "off"
                for r in rows
            )
        ),
    }


def consumed_scenes(run, plan, key, st):
    base = [
        v["scene"]
        for v in plan["scenarios"]["train"][key]
        if v["scene"]["cid"] in st["scout"]
    ]
    extra = [v["scene"] for v in st["s1"]["reference"]]
    ppo = []
    for n in range(1, st["generation"] + 1):
        g = read(run / "generations" / key / f"{n:04d}.json")
        ppo.extend(v["scene"] for v in g["seen"])
        extra.extend(v["scene"] for part in ("screen", "second") for v in g[part])
    return {"training": scene_stats(base + extra + ppo), "ppo": scene_stats(ppo)}


def read_traces(run, s, k):
    st = s["specs"][k]
    snapshots = []
    for i, h in enumerate(st["history"]):
        record = {
            key: h.get(key)
            for key in (
                "generation",
                "actor",
                "elapsed",
                "accepted",
                "v1",
                "retained",
                "worst",
                "winner",
                "effect",
                "rate",
                "radius",
                "pairs",
                "time",
            )
        }
        if i:
            proof = read(run / "generations" / k / f"{i:04d}.json")
            record.update(
                ppo=proof["fit"]["episodes"],
                steps=proof["fit"]["policy_steps"],
                kl=proof["fit"]["specs"][k].get("kl"),
                labels=proof["fit"]["dagger_labels"],
                confirmed=(proof["confirm"] or {}).get("effect"),
                candidates=len(proof["candidates"]),
            )
        snapshots.append(record)
    return snapshots


def summarize_assignments(folder):
    control = folder / "private/session.json"
    if not control.is_file():
        return {}
    d = read(control)
    # Do not export names, endpoints, authorization details or account balances.
    history = d["usage"]
    assigned = next((r for r in reversed(history[:-1]) if "rate" in r), {})
    released = d.get("released")
    events = Path(folder) / "host_events.jsonl"
    attachments = None
    if events.is_file():
        attachments = sum(
            json.loads(line).get("event") == "linux_manager_attached"
            for line in events.read_text().splitlines()
            if line.strip()
        )
    return {
        "requested": d.get("requested"),
        "status": d["phase"],
        "attempt_count": len(d["attempts"]),
        "restored": d.get("restores"),
        "released": released,
        "assigned_at": assigned.get("utc"),
        "snapshot_count": d["last"],
        "local_reconnections": attachments,
        "attempts": [
            {n: a[n] for n in ("gpu", "high", "result")} for a in d["attempts"]
        ],
    }


def summarize(root):
    proof = validate(root)
    plan = read(root / "panel/protocol.json")
    run = root / ("results" if plan["dry"] else "archive/run")
    result = read(run / "results.json")
    state = read(run / "state.json")
    check(
        state["phase"] in ("complete", "partial") and state["test_done"] > 0,
        "no test results",
    )
    if not plan["dry"]:
        check(
            summarize_assignments(root).get("status") == "released",
            "need session closure",
        )
    with zipfile.ZipFile(root / "panel/test.zip") as archive:
        hold = json.loads(archive.read("manifest.json"))["specs"]
    train = read(root / "panel/train/manifest.json")["specs"]
    evidence = read(ROOT / "out/v2/audit/summary.json")
    signals = {z["spec"]: z for z in evidence["specs"]}
    telemetry = []
    for line in (run / "resources.jsonl").read_bytes().splitlines():
        try:
            telemetry.append(json.loads(line))
        except (ValueError, UnicodeError):
            continue
    timing = {}
    before = 0.0
    for name in STAGES:
        if name not in state["stages"]:
            continue
        end = state["stages"][name]
        timing[name] = {"end": end, "seconds": end - before}
        before = end
    test = read(run / "test.lock.json")
    reg = {(r["key"], r["scene"]["cid"]): r for r in test["entries"]}
    extra_lock = read(run / "extra.lock.json") if "extra_lock" in state else {}
    extra_reg = {
        (r["key"], r["scene"]["cid"]): r for r in extra_lock.get("entries", [])
    }
    specs = {}
    training_cpu = sum(state["counts"].get(k + "/train_cpu", 0) for k in state["specs"])
    check(training_cpu > 0, "missing CPU ledger")
    for k in result["ranking"]:
        base = result["specs"][k]
        st = state["specs"][k]
        byid = {r["id"]: r for r in hold[k]}
        cases = []
        for c in base["test"]:
            r = byid[c["cid"]]
            e = reg[k, c["cid"]]
            cases.append(
                dict(
                    c,
                    hero_name=plan["specs"][k]["heroes"][c["hero"]],
                    ilvl=r["ilvl"],
                    description=fight_label(c["scene"]),
                    profile_digest=r["profile_sha256"],
                    talent_digest=r["talent_sha256"],
                    gear_digest=r["gear_sha256"],
                    provenance=r["provenance"],
                    warning_count=len(r["warnings"]),
                    bases=e["seeds"],
                    stride=e["stride"],
                    calls=e["calls"],
                )
            )
        extras = [
            dict(
                c,
                bases=extra_reg[k, c["cid"]]["seeds"],
                stride=extra_reg[k, c["cid"]]["stride"],
            )
            for c in base["extra"]
        ]
        x = train[k]
        if plan["dry"]:
            x = [r for r in x if r["id"] in st["scout"]]
        schema = read(root / "panel/bases" / k / "schema.json")
        cfg = {
            "train_configs": len(x),
            "talents": len({r["talent_sha256"] for r in x}),
            "equipment": len({r["gear_sha256"] for r in x}),
            "level_min": min(r["ilvl"] for r in x),
            "level_max": max(r["ilvl"] for r in x),
            "heroes": plan["specs"][k]["heroes"],
            "ilvl_focus": sum(320 <= r["ilvl"] <= 340 for r in x),
            "static_kinds": dict(Counter(r["kind"] for r in x)),
            "provenance": dict(Counter(r["provenance"] for r in x)),
            "sets": len({identity(r["sets"]) for r in x}),
            "effects": len({identity(r["effects"]) for r in x}),
            "weapons": len({identity(r["weapons"]) for r in x}),
            "scenes": consumed_scenes(run, plan, k, st),
            "resources": schema.get(
                "resources", ["energy", "combo_points"] if k == "rogue_subtlety" else []
            ),
            "actions": len(schema["actions"]),
            "prior": bool(plan["specs"][k]["initial"]),
        }
        traces = read_traces(run, state, k)
        for index, trace in enumerate(traces[1:], 1):
            trace["reason"] = PROMOTION[
                proof["search"]["specs"][k]["reasons"][str(index)]
            ]
        field = base["selected"]
        selected = st["champion"] if field == "leader" else field + ".head"
        from_dev = next(
            (i for i, h in enumerate(traces) if h["actor"] == selected), None
        )
        stats = proof["training"][k]
        summary = base["all"]
        diag = base["ablation"]
        mid = [c["metrics"].get("suffix_gain") for c in cases if c["scene"]["takeover"]]
        specs[k] = {
            "key": k,
            "name": NAMES[k],
            "color": color(k),
            "experimental": k in EXTRA,
            "team": base["metric"] == "raid_dps",
            "all": summary,
            "groups": base["groups"],
            "v1": base["v1"],
            "previous": base.get("previous"),
            "proposal": base.get("proposal"),
            "proposal_name": st["dev"].get("proposal"),
            "retained": st["files"]["v2.head"] == st["files"].get("previous.head"),
            "change": avg(
                [(c["dps"]["v2"] - c["dps"]["v1"]) / c["dps"]["native"] for c in cases]
            ),
            "worse_v1": sum(c["dps"]["v2"] < c["dps"]["v1"] for c in cases),
            "winner": selected,
            "selection": field,
            "first_gen": from_dev,
            "dev": st["dev"]["dev_mean"],
            "dev_v1": st["dev"]["v1_mean"],
            "required": st["dev"]["required"],
            "guard": base["fallback"],
            "generations": base["generation"],
            "promotions": base["accepted"],
            "cpu": base["counts"].get("train_cpu"),
            "cpu_share": base["counts"]["train_cpu"] / training_cpu,
            "cpu_goal": (plan["training_cpu"][k] / 100 if not plan["dry"]
                         and k in plan.get("training_cpu", {}) else None),
            "simple_prefix": base["counts"].get("train_takeover", 0),
            "counts": base["counts"],
            "games": {
                split: details["episodes"].get(k, 0)
                for split, details in proof["verification"].items()
            },
            "gen": traces,
            "training": stats,
            "replay": st.get("transferred"),
            "signals": signals[k],
            "configs": cfg,
            "domain": coverage(x, byid, cases),
            "extra": base["supplemental"],
            "extras": extras,
            "dev_cases": st["dev"]["observations"],
            "ablations": diag,
            "model": base["model"],
            "suffix": avg(mid),
            "latency_us": base["ns_per_inference"] / 1000,
            "cases": cases,
            "worst": next(
                c["cid"] for c in cases if c["gain"] == min(g["gain"] for g in cases)
            ),
        }
    individual = [q for q in specs.values() if not q["team"]]
    ordinary = [q for q in individual if not q["experimental"]]
    teams = [q for q in specs.values() if q["team"]]
    by_cohort = {}
    for label, cohort in [
        ("actor", individual),
        ("main", ordinary),
        ("team", teams),
        ("all", list(specs.values())),
    ]:
        if not cohort:
            continue
        cells = [c for v in cohort for c in v["cases"]]
        by_cohort[label] = {
            "count": len(cohort),
            "positives": sum(r["all"]["gain"] > 0 for r in cohort),
            "beat_v1": sum(r["change"] > 1e-12 for r in cohort),
            "v1": avg([q["v1"] for q in cohort]),
            "mean": avg([q["all"]["gain"] for q in cohort]),
            "outcomes": aggregate(cells),
            "failure_counts": dict(Counter(tag for c in cells for tag in c["reasons"])),
            "passed_specs": sum(q["all"]["passed"] == 24 for q in cohort),
            "groups": {
                name: aggregate([c for c in cells if test(c)])
                for name, test in [
                    *((k, lambda c, k=k: c["kind"] == k) for k in GROUPS),
                    ("joint_in", lambda c: c["kind"] != "low"),
                    ("normal", lambda c: not c["scene"]["takeover"]),
                    ("takeover", lambda c: c["scene"]["takeover"]),
                    ("waves", lambda c: c["scene"]["waves"]),
                ]
            },
            "ablations": {
                f: avg([q["ablations"].get(f, {}).get("delta") for q in cohort])
                for f in ("no_history", "no_config", "no_mechanics", "no_targets")
            },
        }
    return {
        "proof": proof,
        "third": third(plan),
        "has_proposal": bool(plan.get("compare_proposal")),
        "training_cpu_s": training_cpu,
        "schedule": plan.get("training_cpu", {}),
        "test_allocation": test["details"].get("allocation"),
        "game": plan["game"],
        "parent": plan.get("lineage", {}).get("parent"),
        "source": plan["commit"],
        "time": timing,
        "specs": specs,
        "class_averages": by_cohort,
        "minimum": plan["minimum"],
        "ranking": result["ranking"],
        "hardware": state["hardware"],
        "host": summarize_assignments(root),
        "resource": resource_summary(telemetry),
        "meter": [
            {k: v for k, v in r.items() if k not in ("cpu_pct", "cpu_s")}
            for r in telemetry
        ],
        "cpu": account_capacity(root, state),
        "generations": state["generations"],
        "optimizer": state["fit_calls"],
        "elapsed": state["elapsed"],
        "fit_seconds": state["fit_s"],
        "reported": state["started"],
        "stats": {k: v for k, v in state["counts"].items() if "/" not in k},
        "features": evidence["totals"],
        "gate": state["family"],
        "test_n": test["details"]["per_batch"],
        "extra_n": extra_lock.get("details", {}).get("n"),
        "extra_lock": state.get("extra_lock"),
        "static_width": plan["features"],
        "lock": state["test_lock"],
        "dev_lock": state["dev_lock"],
        "protocol": state["protocol"],
        "closed": result["full"],
    }
