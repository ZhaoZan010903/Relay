"""One pre-registered MLP per specialization. Only dev can select a checkpoint."""

from __future__ import annotations
from collections import defaultdict
import dataclasses
import numpy as np
from . import cost
from .design import check, Scene, read, save, digest, RANGES, CRITERIA, ARMS, DEV_ARMS, third, FOCUS
from .scores import required, verify_gate
from .runtime import compact_npz, clock
from .learner import ablate
from .selection import merit

PREFIX = ("takeover_time", "prefix_damage", "prefix_calls", "prefix_potion_used")
VALID_HEADS = ("leader", "bc", "s1", "damped")


def models(run, split):
    arms = tuple(run.input.plan.get("dev_arms", DEV_ARMS)) if split == "dev" else tuple(
        run.input.plan.get("blind_arms", ARMS))
    keys = ["v1.rly"] + [name + ".head" for name in arms if name not in ("native", "v1")]
    result = {}
    for k, r in run.state["specs"].items():
        result[k] = {name: r["files"][name] for name in keys}
        for n, h in result[k].items():
            check(digest(run.model(k, n)) == h, "freeze modified bytes")
    return result


def seed_base(run, split):
    if run.smoke:
        return 30_550_000_000 if split == "dev" else 30_680_000_000
    return RANGES[split][0] + run.input.plan["nonce"] * (3000 if split == "dev" else 17500)


def check_prefix(scene, results):
    if not scene.takeover:
        return
    first = results[0].metrics
    check(
        first is not None and np.all(first["takeover_time"] >= scene.takeover), "missing prefix record"
    )
    for r in results[1:]:
        for key in PREFIX:
            check(
                r.metrics is not None and np.array_equal(first[key], r.metrics[key]),
                f"unpaired combat prefix {scene.spec}/{scene.cid} {key}",
            )


def unique(arms, files):
    """Re-use only bit-identical parameter sets with identical execution options."""
    calls = []
    index = []
    known = {}
    for a in arms:
        key = (files[a + ".head"], a == "no_history") if a not in ("native", "v1") else a
        if key not in known:
            known[key] = len(calls)
            calls.append(a)
        index.append(known[key])
    return calls, index


def plan_entries(run, split, mdls, n, *, extra=False):
    n_batch = 1 if split == "dev" else 3
    # Interleave specialists by round. One entry always contains all three
    # seed batches, so a stopped suffix cannot benefit a selected checkpoint.
    rows = list(cost.cases(run, split))
    keys = run.keys
    at = {key: i for i, key in enumerate(keys)}
    rows.sort(key=lambda row: (int(row[1].cid.rsplit("_", 1)[-1]), at[row[0]]))
    seed = seed_base(run, split) + (24_000_000 if extra else 0)
    output = []
    for i, (k, scene, arms, item) in enumerate(rows):
        if isinstance(n, dict) and (k, scene.cid) in n:
            count = int(n[k, scene.cid])
        else:
            count = cost.per_cell(scene, int(n[k] if isinstance(n, dict) else n))
        check(2 <= count <= 4096, "bad matrix size")
        if extra:
            arms = ["native", "v2"]
        calls, index = unique(arms, mdls[k])
        stride = 2 if scene.takeover else 1
        bases = [seed + b * (count * stride + 1) for b in range(n_batch)]
        seed += n_batch * (count * stride + 1)
        output.append(
            dict(
                id=i,
                key=k,
                scene=dataclasses.asdict(scene),
                kind=item["kind"],
                hero=item["hero"],
                arms=arms,
                calls=calls,
                index=index,
                seeds=bases,
                stride=stride,
                n=count,
            )
        )
    check(seed < seed_base(run, split) + (48_000_000 if extra else 24_000_000), "seed block exhausted")
    return output


def seconds(run, entries):
    c = run.state["cost"]
    return sum(
        cost.timing(c, Scene.load(e["scene"]), e["n"], a) * len(e["seeds"])
        for e in entries
        for a in e["calls"]
    )


def lock(run, split, n, details=None):
    state = run.state
    check(
        split + "_lock" not in state and (run.input.phase, split) in (("train", "dev"), ("dev", "test")),
        "duplicate or out of order experiment",
    )
    mdls = models(run, split)
    entries = plan_entries(run, split, mdls, n)
    path = run.out / (split + ".lock.json")
    value = dict(
        split=split,
        protocol=run.input.fingerprint,
        source=state["source"],
        models=mdls,
        seconds=seconds(run, entries),
        entries=entries,
        criteria=CRITERIA,
        details=details or {},
        previous=state["log_sha"],
        elapsed=run.elapsed(),
        ordinal=state["serial"],
    )
    save(path, value)
    state[split + "_lock"] = digest(path)
    state[split + "_target"] = len(entries)
    state[split + "_start"] = run.elapsed()
    state[split + "_wall"] = 0.0
    state[split + "_receipts"] = []
    run.advance(split)
    run.input.unlock(split, state[split + "_lock"])


def freeze_dev(run):
    verify_gate()
    lock(
        run,
        "dev",
        run.state["dev_n"],
        dict(
            choices=tuple(run.input.plan["dev_arms"][2:]),
            rule="mean + .16 q20 + .035 min; one checkpoint per specialization",
            diagnostic="v1",
            fit_allowed=False,
        ),
    )


def prepare_calls(run, entry):
    s = Scene.load(entry["scene"])
    return run.submit(
        [run.input.job(s, b, entry["n"], a) for b in entry["seeds"] for a in entry["calls"]]
    )


def fold(run, e, futures):
    raw = run.join(futures)
    x = Scene.load(e["scene"])
    b = len(e["seeds"])
    m = len(e["calls"])
    scores = []
    detail = []
    mechanisms = []
    durations = []
    for j in range(b):
        jobs = raw[j * m : (j + 1) * m]
        check_prefix(x, jobs)
        check(jobs[0].score.min() > 0, "invalid baseline")
        scores.append([r.score for r in jobs])
        durations.append([r.cpu for r in jobs])
        for idx, r in enumerate(jobs):
            if r.metrics is not None:
                detail.append((j, idx, r.metrics))
                if third(run.input.plan):
                    check(r.mechanism is not None, "missing mechanism counters")
                    mechanisms.append(r.mechanism["counters"].astype("<f4"))
    data = dict(score=np.stack(scores), cpu=np.stack(durations))
    # All non-native schedules have metrics, as do observed native prefixes.
    if detail:
        data["arms"] = np.array([(j, i) for j, i, _ in detail], dtype="i4")
        data["metrics"] = np.stack([v for _, _, v in detail])
        if mechanisms:
            data["mechanism"] = np.stack(mechanisms)
    return data


def evaluate(run, split):
    s = run.state
    path = run.out / (split + ".lock.json")
    check(digest(path) == s[split + "_lock"], "matrix changed")
    matrix = read(path)
    entries = matrix["entries"]
    i = s[split + "_done"]
    width = max(2, run.workers * (3 if split == "dev" else 1)) if not run.smoke else 2
    # Bounded pipeline. At each checkpoint at most one group is prefetched.
    pending = {}
    while i < len(entries):
        start = clock()
        j = min(len(entries), i + width)
        if split != "dev" and not run.smoke and run.remaining() < 46 and not pending:
            break
        prefetch = j if run.remaining() < 70 and not run.smoke else min(len(entries), j + width)
        for target in range(i, prefetch):
            if target not in pending:
                pending[target] = prepare_calls(run, entries[target])
        arrays = {}
        for q in range(i, j):
            for k, v in fold(run, entries[q], pending.pop(q)).items():
                arrays[f"{q}_{k}"] = v
        name = f"{split}/{i:04d}-{j:04d}.npz"
        result = run.out / name
        compact_npz(result, **arrays)
        dt = clock() - start
        s[split + "_wall"] += dt
        s[split + "_done"] = j
        s[split + "_receipts"].append(dict(path=name, sha=digest(result), begin=i, end=j, seconds=dt))
        run.commit("matrix", matrix=split, begin=i, end=j, sha=digest(result))
        i = j
    check(not pending, "preload left pending")
    return i == len(entries)


def read_results(out, state, split, allow_partial=False):
    path = out / (split + ".lock.json")
    check(digest(path) == state[split + "_lock"], "matrix hash")
    matrix = read(path)
    entries = matrix["entries"]
    offset = 0
    check(allow_partial or state[split + "_done"] == len(entries), "premature unblinding")
    for piece in state[split + "_receipts"]:
        file = out / piece["path"]
        check(digest(file) == piece["sha"] and piece["begin"] == offset, "missing or changed evidence")
        with np.load(file, allow_pickle=False) as archive:
            for row in entries[piece["begin"] : piece["end"]]:
                prefix = str(offset) + "_"
                raw = archive[prefix + "score"]
                check(
                    raw.shape == (len(row["seeds"]), len(row["calls"]), row["n"])
                    and np.all(np.isfinite(raw))
                    and raw[:, 0].min() > 0,
                    "scores",
                )
                m = archive[prefix + "metrics"]
                pairs = archive[prefix + "arms"]
                meta = {row["calls"][ind]: [] for b, ind in pairs}
                for (b, ind), block in zip(pairs, m):
                    meta[row["calls"][ind]].append(block)
                by_arm = {name: raw[:, ind] for name, ind in zip(row["arms"], row["index"])}
                stats = {k: np.stack(v) for k, v in meta.items()}
                yield row, by_arm, stats
                offset += 1
    check(offset == state[split + "_done"], "incomplete coverage")


def development(run):
    s = run.state
    check(evaluate(run, "dev"), "development matrix incomplete")
    entries = defaultdict(list)
    for row, values, _ in read_results(run.out, s, "dev"):
        ref = values["native"]
        gains = {a: float(values[a].mean() / ref.mean() - 1) for a in row["arms"][1:]}
        sd = {a: float((values[a] - ref).std(ddof=1) / ref.mean()) for a in row["arms"][1:]}
        entries[row["key"]].append(dict(scene=row["scene"], kind=row["kind"], gains=gains, sd=sd))
    family = max(180, sum(1 for _ in cost.cases(run, "test")))
    s["family"] = family
    for k, bank in entries.items():
        r = s["specs"][k]
        shortlist = tuple(run.input.plan["dev_arms"][2:])
        all_arms = (*shortlist, "v1")
        vectors = {a: np.array([y["gains"][a] for y in bank]) for a in all_arms}
        utility = {a: merit(v) for a, v in vectors.items()}
        who = max(shortlist, key=utility.get)
        if "previous" in shortlist:
            before, after = vectors["previous"], vectors[who]
            if (
                utility[who] <= utility["previous"]
                or after.mean() <= before.mean()
                or np.quantile(after, 0.1) < np.quantile(before, 0.1) - 0.005
            ):
                who = "previous"
        # Never allow the original MLP to masquerade as a learned v2.
        # Its deployment recommendation remains separate from the submission.
        a = vectors[who]
        b = vectors["v1"]
        fallback = bool(
            utility[who] <= utility["v1"]
            or a.mean() <= b.mean()
            or np.quantile(a, 0.1) < np.quantile(b, 0.1) - 0.005
        )
        raw = run.model(k, who + ".head").read_bytes()
        run.weight(k, "v2.head", raw)
        proposal = None
        if run.input.plan.get("compare_proposal"):
            # Freeze the strongest distinct update on DEV. It is a descriptive
            # control, never a second submission or a selector after unblinding.
            hashes = r["files"]
            fresh = [a for a in shortlist
                     if hashes[a + ".head"] != hashes["previous.head"]]
            check(fresh, "no new specialist checkpoint")
            proposal = max(fresh, key=utility.get)
            run.weight(k, "proposal.head", run.model(k, proposal + ".head").read_bytes())
        diagnostics = [
            ("no_history", "history"),
            ("no_config", "config"),
            ("no_mechanics", "mechanics"),
        ]
        if third(run.input.plan):
            diagnostics.append(("no_targets", "targets"))
        for name, opt in diagnostics:
            run.weight(k, name + ".head", ablate(raw, **{opt: False}))
        sd = max(0.0001, max(y["sd"][who] for y in bank)) * CRITERIA["dev_sd_multiplier"]
        r["dev"] = dict(
            chosen=who,
            proposal=proposal,
            score=utility,
            observations=bank,
            fallback=fallback,
            dev_mean=float(a.mean()),
            v1_mean=float(b.mean()),
            sd=sd,
            required=required(sd, family),
        )
    check(len(entries) == len(run.keys), "missing development coverage")
    run.advance("freeze_test")


def powered_design(run, budget, files):
    """Pre-allocate complete triples without consulting a blind outcome.

    Cover every fixture first. Spend the remainder on full-power cells in a
    round robin, preferring the named specializations and add-wave probes.
    This affects sample size only. The multiplicity family still includes
    every planned cell and all overall results remain equally weighted.
    """
    check(run.input.phase == "dev" and "test_lock" not in run.state, "late power allocation")
    spec = run.state["specs"]
    coeff = run.state["cost"]
    rows = []
    for k, scene, arms, _ in cost.cases(run, "test"):
        calls, _ = unique(arms, files[k])
        def estimate(n, names=calls, scenario=scene):
            return 3.0 * sum(cost.timing(coeff, scenario, n, a) for a in names)
        x = estimate(2)
        slope = (estimate(202) - x) / 200
        rows.append((k, scene, x, slope))
    def uniform(n):
        return sum(x + (cost.per_cell(t, n) - 2) * slope for k, t, x, slope in rows)
    # Reserve 35% for fully powered tests. If uniform coverage is cheap
    # enough, also ensure the formal 200-pair floor including takeovers.
    limit = max(0.65 * budget, min(uniform(600), 0.78 * budget)) if uniform(600) <= budget else 0.65 * budget
    low, high = 2, 4096
    while low < high:
        mid = (low + high + 1) // 2
        if uniform(mid) <= limit:
            low = mid
        else:
            high = mid - 1
    available = max(0, budget - uniform(low))
    sizes = {}
    queues = defaultdict(list)
    for k, scene, x, slope in rows:
        key = (k, scene.cid)
        base = sizes[key] = cost.per_cell(scene, low)
        goal = max(200, spec[k]["dev"]["required"])
        if base < goal <= 4096:
            queues[k].append((not bool(scene.waves), (goal - base) * slope, key, goal))
    for q in queues.values():
        q.sort()
    chosen = []
    for j in range(max(map(len, queues.values()), default=0)):
        order = sorted(
            (k for k, q in queues.items() if len(q) > j),
            key=lambda k: (-FOCUS.get(k, 0), queues[k][j][1], k),
        )
        for k in order:
            _, extra, key, goal = queues[k][j]
            if extra <= available:
                sizes[key] = goal
                chosen.append(list(key))
                available -= extra
    # Reuse residual time evenly when the next full triple is unaffordable.
    lo, hi = low, 4096
    while lo < hi:
        mid = (lo + hi + 1) // 2
        used = sum(
            slope * max(0, cost.per_cell(scene, mid) - sizes[k, scene.cid])
            for k, scene, x, slope in rows
        )
        if used <= available:
            lo = mid
        else:
            hi = mid - 1
    for k, t, _, _ in rows:
        sizes[k, t.cid] = max(sizes[k, t.cid], cost.per_cell(t, lo))
    return sizes, dict(floor_n=lo, targeted=chosen, method="dev_power_round_robin",
                       largest_n=max(sizes.values()), first_pass=low, model_seconds=budget)


def freeze_test(run):
    s = run.state
    dev = read(run.out / "dev.lock.json")
    ratio = s["dev_wall"] / max(0.001, dev["seconds"])
    # Measure the cost of the whole matrix, including Python and disk, using
    # development latency only. No test outcome can drive the sample size.
    correction = float(np.clip(ratio, 0.43, 2.75))
    allocation = {}
    if run.smoke:
        n = 2
    elif third(run.input.plan):
        available = max(0.0, (run.remaining() - 106) * 0.86)
        n, allocation = powered_design(run, available / correction, models(run, "test"))
    else:
        a = cost.matrix_seconds(run, "test", 2) * correction
        slope = (cost.matrix_seconds(run, "test", 202) * correction - a) / 200.0
        available = max(0.0, (run.remaining() - 78) * 0.88)
        n = max(2, min(4096, int(2 + (available - a) / max(0.0001, slope))))
    details = dict(
        family=s["family"],
        per_batch=allocation["floor_n"] if allocation else n,
        allocation=allocation,
        batches=3,
        wall_correction=correction,
        dev_required={k: v["dev"]["required"] for k, v in s["specs"].items()},
        sd={k: v["dev"]["sd"] for k, v in s["specs"].items()},
        minimum=200,
        proposal="descriptive only, highest DEV merit among heads distinct from previous"
        if run.input.plan.get("compare_proposal") else None,
        remaining=run.remaining(),
        extra_rule="full independent two-arm robustness matrix only if time allows; never pool",
    )
    lock(run, "test", n, details)


def blind(run):
    s = run.state
    covered = evaluate(run, "test")
    # A completely separate replication, sized *only* from elapsed seconds.
    # Test scores stay closed through both commitments. No re-fitting allowed.
    if covered and not run.smoke:
        done = read(run.out / "test.lock.json")
        mdls = done["models"]
        ratio = s["test_wall"] / max(0.001, done["seconds"])
        fixed = seconds(run, plan_entries(run, "test", mdls, 2, extra=True)) * ratio
        slope = (seconds(run, plan_entries(run, "test", mdls, 102, extra=True)) * ratio - fixed) / 100
        available = max(0.0, (run.remaining() - 48) * 0.91)
        n = int(2 + (available - fixed) / max(0.0001, slope))
        if n >= 4 and run.remaining() > 115:
            rows = plan_entries(run, "test", mdls, min(4096, n), extra=True)
            path = run.out / "extra.lock.json"
            save(
                path,
                {
                    **done,
                    "entries": rows,
                    "split": "extra",
                    "elapsed": run.elapsed(),
                    "previous": s["log_sha"],
                    "ordinal": s["serial"],
                    "seconds": seconds(run, rows),
                    "details": dict(n=min(n, 4096), purpose="independent follow-up; descriptive only"),
                },
            )
            s.update(
                extra_lock=digest(path),
                extra_target=len(rows),
                extra_done=0,
                extra_receipts=[],
                extra_wall=0.0,
            )
            run.advance("extra")
            return
    run.advance("publish")
