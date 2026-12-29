"""Execution-time planner. No blind results or rewards enter these formulas."""

from __future__ import annotations
import numpy as np
from .design import Scene, DEV_ARMS, FOCUS, LEADS, third, check


def work(scene):
    # Integral of concurrent targets, then separate cost for combat time.
    targets = scene.n + sum(duration * n / scene.seconds for _, duration, n in scene.waves)
    return (scene.seconds / 180.0) * (0.66 + 0.16 * targets)


def calibrate(run):
    st = run.state
    est = {}
    for key, k in st["specs"].items():
        rows = k["scout"]
        scenes = run.input.scenes["train"][key]
        indexed = [(scenes[c], r) for c, r in rows.items() if not scenes[c].takeover]
        X = np.array([[1.0, (r["n"] + 1) * work(a)] for a, r in indexed])
        costs = {}
        for arm in ("cpu0", "cpu1"):
            y = np.array([r[arm] for _, r in indexed])
            a, b = np.linalg.lstsq(X, y, rcond=None)[0]
            a = max(0.0006, min(a, float(np.quantile(y, 0.20)) * 0.92))
            b = max(0.0001, max(float(b), 0.95 * (float(y.mean()) - a) / float(X[:, 1].mean())))
            costs[arm] = [float(a), float(b)]
            actual = [
                r[arm] / r["n"] / (a + 2 * b * work(scenes[c]))
                for c, r in rows.items()
                if scenes[c].takeover
            ]
            costs[arm + "_takeover"] = float(np.median(actual)) if actual else 1.0
        costs["factor"] = 1.30
        est[key] = costs
    capacity = st.get("scout_perf", {}).get("ratio", 0.8 * run.workers)
    # Allow for small startup jobs and bounded Python overhead. Calibrate again
    # on real conditional heads before sizing the blind matrix.
    return dict(cores=float(min(run.workers, max(0.32 * run.workers, capacity))), models=est)


def timing(cost, s, n, arm):
    m = cost["models"][s.spec]
    a, b = m["cpu0" if arm == "native" else "cpu1"]
    mult = 1.0 if arm in ("native", "v1") else m["factor"]
    if s.takeover:
        return (
            m[("cpu0" if arm == "native" else "cpu1") + "_takeover"]
            * n
            * (a + mult * b * 2 * work(s))
            / cost["cores"]
        )
    return (a + mult * b * (n + 1) * work(s)) / cost["cores"]


def calibrate_heads(run, k, tasks, total_cpu):
    cost = run.state["cost"]
    predicted = sum(timing(cost, a, n, "v1") for a, n in tasks) * cost["cores"]
    factor = total_cpu / max(0.00001, predicted)
    cost["models"][k]["factor"] = float(np.clip(factor, 1.0, 5.0))


def diagnostic_arms(index, slot):
    # Same held-out case for static, state and recent-action ablations.
    # Four matched contexts per spec, one per generalization stratum.
    arms = ["native", "v1", "v2"]
    if index % 6 == slot % 6:
        arms.extend(["no_history", "no_config", "no_mechanics"])
    return arms


def cases(run, split):
    for i, k in enumerate(run.keys):
        entries = run.input.plan["scenarios"][split][k]
        for j, item in enumerate(entries):
            if run.smoke and j not in (
                0,
                next(x for x, v in enumerate(entries) if v["scene"]["takeover"] and x > 0),
            ):
                continue
            t = Scene.load(item["scene"])
            arms = (
                diagnostic_arms(j, 0 if run.smoke else i + j // 6)
                if split == "test"
                else list(run.input.plan.get("dev_arms", DEV_ARMS))
            )
            if split == "test" and third(run.input.plan):
                if "lineage" in run.input.plan:
                    arms.append("previous")
                if run.input.plan.get("compare_proposal"):
                    arms.append("proposal")
                if "no_history" in arms:
                    arms.append("no_targets")
            yield k, t, arms, item


def per_cell(scene, n):
    # A new process + full native warmup per seed for a takeover. Allocate
    # one third as many pairs. This changes no formal standard or cell weight.
    return max(2, n // 3) if scene.takeover else n


def matrix_seconds(run, split, n):
    return sum(
        timing(run.state["cost"], t, per_cell(t, n), a)
        for _, t, arms, _ in cases(run, split)
        for a in arms
    ) * (3 if split == "test" else 1)


def plan_phases(run):
    if run.smoke:
        return dict(fit_until=run.limit, dev_n=2)
    left = run.remaining()
    # Always reserve fresh seed groups for all specialists. Allocate more
    # validation time if simulations are expensive, never inspect blind gains.
    dev2 = matrix_seconds(run, "dev", 2)
    dev32 = matrix_seconds(run, "dev", 32)
    bmin = matrix_seconds(run, "test", 2)
    desired = max(0.24 * run.limit, 1.32 * bmin)
    dev_budget = min(max(0.125 * run.limit, 1.23 * dev2), left * 0.22)
    per = (dev32 - dev2) / 30
    cap = max(3, int(2 + (dev_budget - dev2) / max(0.1, per)))
    n = min(512, cap)
    dev = matrix_seconds(run, "dev", n)
    end = run.limit - max(75, run.limit * 0.01) - desired - dev
    return dict(
        fit_until=min(run.limit - 95, max(run.elapsed() + max(75.0, 0.22 * left), end)),
        dev_n=n,
        dev_duration=dev,
        test_budget=desired,
        first_floor=bmin,
    )


def volume(run, k):
    data = run.state
    spec = data["specs"][k]
    rate = data["cost"]
    scene = Scene(k, "unit", 3, 180)
    avg = timing(rate, scene, 10, "v2")
    nominal = avg * 90 + 1.0
    estimate = max(0.4, spec.get("gen_time", nominal))
    available = max(1.0, data["fit_until"] - run.elapsed())
    deficit = max(1, sum(x["generation"] == 0 for x in data["specs"].values()))
    ideal = min(42.0, max(1.0, 0.68 * available / max(2 * len(run.keys), deficit)))
    if all(x["generation"] for x in data["specs"].values()):
        ideal = float(
            np.clip((data["fit_until"] - data["fit_start"]) / max(1, len(run.keys) * 4), 4.0, 45.0)
        )
    if third(run.input.plan):
        ideal = min(ideal, 0.65 * available, 46 if k in FOCUS else 29)
    scale = float(np.clip(ideal / estimate, 0.055, 4.0))
    scale *= 1 + 0.09 * min(3, spec["stale"])
    updated = min(4.0, scale)
    if run.smoke:
        return dict(volume=0.08, contexts=2, rolls=1, tests=3, n=2, rechecks=3, confirm_n=2, steps=2)
    return dict(
        volume=updated,
        contexts=max(3, round(8 * updated**0.42)),
        rolls=max(2, round((6 if k in LEADS else 4) * updated**0.48)),
        tests=max(5, round(11 * updated**0.35)),
        n=max(3, round(12 * updated**0.6)),
        rechecks=max(7, round(19 * updated**0.35)),
        confirm_n=max(5, round(32 * updated**0.63)),
        steps=max(8, min(40, round((29 if k in LEADS else 20) * updated**0.18))),
    )


def priority(run, k):
    s = run.state["specs"][k]
    rows = list(s["scout"].values())
    weak = sum(r["gain"] < 0.005 for r in rows) / len(rows)
    uncertainty = min(0.04, sum(r["uncertainty"] for r in rows) / len(rows)) / 0.04
    potential = max(0.0, min(1.0, s.get("last_signal", 0.0) / 0.01))
    weight = 1 + weak * 0.32 + uncertainty * 0.20 + potential * 0.35
    return s["generation"] / weight, -run.state["cost"]["models"][k]["cpu1"][1], k


def shares(run):
    """Allocate measured CPU seconds, including warmups, on TRAIN only."""
    check(run.input.phase == "train" and "dev_lock" not in run.state, "late allocation")
    rest = [k for k in run.keys if k not in FOCUS]
    target = {k: FOCUS[k] / 100 for k in run.keys if k in FOCUS}
    if rest:
        need = {}
        for k in rest:
            st = run.state["specs"][k]
            rows = list(st["scout"].values())
            weak = np.mean([min(1, max(0, (0.005 - r["gain"]) / 0.035)) for r in rows])
            uncertain = np.mean([min(1, r["uncertainty"] / 0.035) for r in rows])
            confused = np.mean([r["mistakes"] for r in rows])
            potential = max(0.0, min(1.0, st.get("last_signal", 0.0) / 0.01))
            need[k] = float(0.05 + weak + uncertain * 0.35 + confused * 0.45 + potential * 0.5)
        pool = 1 - sum(target.values())
        total = sum(need.values())
        target.update({k: pool * (0.60 / len(rest) + 0.40 * need[k] / total) for k in rest})
    total = sum(target.values())
    return {k: x / total for k, x in target.items()}


def choose_next(run):
    state = run.state
    counts = [r["generation"] for r in state["specs"].values()]
    if third(run.input.plan) and not run.smoke:
        weights = shares(run)
        # Guarantee the initial round even for low-variance specialists.
        pending = [k for k in run.keys if not state["specs"][k]["generation"]]
        if pending:
            return min(pending, key=lambda k: (-weights[k], k))
        remaining = state["fit_until"] - run.elapsed()
        if remaining < 12:
            return None
        possible = []
        for k in run.keys:
            spec = state["specs"][k]
            forecast = spec["gen_time"] * volume(run, k)["volume"]
            if remaining >= max(10, 1.15 * forecast):
                spent = run.counts[k + "/train_cpu"]
                possible.append((spent / weights[k], k))
        return min(possible)[1] if possible else None
    possible = [k for k in run.keys if state["specs"][k]["generation"] <= min(counts) + 2]
    for k in sorted(possible, key=lambda x: priority(run, x)):
        r = state["specs"][k]
        if not r["generation"]:
            return k
        if run.smoke:
            return None
        remaining = state["fit_until"] - run.elapsed()
        if remaining > max(3.0, r["gen_time"] * volume(run, k)["volume"] * 1.10):
            return k
    return None
