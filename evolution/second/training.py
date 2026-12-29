"""Train using real demonstrations and corrections at states visited by each policy."""

from __future__ import annotations
import dataclasses, math
import numpy as np
import torch
from evolution.arena import learn as foundation
from .learner import initialize, Episode
from .bridge.engine import Result, dtype
from .design import Scene, check, digest, save, identity, focus_seed, LEADS, FOCUS, third
from .runtime import compact_npz, clock


def config(run, k, cid):
    check(run.input.phase == "train", "replay cannot access non-training rows")
    return np.asarray(run.input.rows["train"][k][cid]["static"], np.float32)


def base(run, k):
    return run.model(k, "v1.rly")


def select_steps(steps, cap, rng):
    if len(steps) > cap:
        return steps[np.sort(rng.choice(len(steps), size=cap, replace=False))]
    return steps.copy()


def disagreement(steps):
    """One error per decision even when both the ability and its target differ."""
    wrong = steps["label"] != steps["a"]
    if "label_cast" in steps.dtype.names:
        wrong |= (steps["label_cast"] >= 0) & (steps["label_cast"] != steps["cast"])
    return wrong


def supervised_steps(steps, cap, rng):
    """Sample rare abilities and secondary casts without reweighting PPO."""
    if len(steps) <= cap or cap < 4 or "label_cast" not in steps.dtype.names:
        return select_steps(steps, cap, rng)
    y = steps["label"]
    check((y >= 0).all(), "unlabeled supervision")
    chosen = rng.choice(len(steps), 3 * cap // 4, replace=False)
    support = np.bincount(y)[y]
    weights = 1.0 / np.sqrt(support)
    weights *= np.where(disagreement(steps), 2, 1)
    other = (steps["label_cast"] >= 0) & (steps["label_cast"] != steps["current"])
    weights *= np.where(other, 3, 1)
    weights[chosen] = 0
    rest = rng.choice(len(steps), cap - len(chosen), replace=False, p=weights / weights.sum())
    return steps[np.sort(np.r_[chosen, rest])].copy()


def learnable(x):
    return (x["mask"] & (x["mask"] - np.uint64(1))) != 0


def cache(run, k, name, rows):
    """Typed arrays, not Python objects. Historical policies can supply labels, never PPO ratios."""
    path = run.out / "replay" / k / (name + ".npz")
    arrays = {}
    markers = []
    for kind, cid, steps in rows:
        if not len(steps):
            continue
        arrays["block%d" % len(markers)] = steps
        markers.append((kind, cid))
    check(markers, "empty label reservoir")
    compact_npz(path, keys=np.asarray(markers, dtype="U96"), **arrays)
    run.state["specs"][k]["evidence"][name] = digest(path)


def cached(run, k, kind, cap):
    path = run.out / "replay" / k / (kind + ".npz")
    check(digest(path) == run.state["specs"][k]["evidence"][kind], "replay changed")
    out = []
    rng = np.random.default_rng(focus_seed(k, kind, cap))
    source = base(run, k)
    with np.load(path, allow_pickle=False) as f:
        keys = f["keys"]
        for i, (role, id_) in enumerate(keys):
            r = Result(
                score=np.empty(0),
                cpu=0.0,
                time=0.0,
                steps=supervised_steps(f["block%d" % i], max(2, cap // len(keys)), rng),
            )
            x = config(run, k, str(id_))
            check(role in ("teacher", "dagger"), "old policy data cannot be PPO")
            out.append(
                Episode(x, teacher=r, base=source)
                if role == "teacher"
                else Episode(x, rollout=r)
            )
    return out


def historical(run, k):
    """A small, supervised replay sample. Never treat an older trajectory as on-policy."""
    if "lineage" not in run.input.plan:
        return []
    check(
        run.input.phase == "train" and "dev_lock" not in run.state,
        "replay after training",
    )
    ref = run.input.plan["lineage"]["records"][k]["memory"]
    archive = run.input.root / "bases" / k / "supervised.npz"
    check(digest(archive) == ref["sha"], "previous training reservoir changed")
    with np.load(archive, allow_pickle=False) as records:
        frames = records["steps"]
        inputs = records["inputs"]
        offsets = records["offsets"]
        tags = records["tags"]
    check(
        frames.dtype == dtype(len(run.input.schemas[k]["features"]))
        and len(frames) == ref["rows"] == offsets[-1]
        and len(tags) == len(offsets) - 1 == ref["groups"]
        and offsets[0] == 0
        and np.all(np.diff(offsets) > 0)
        and not frames["q"].any()
        and not frames["lp"].any()
        and not frames["target"].any()
        and not frames["value"].any(),
        "historical response may not contain returns or behavior probabilities",
    )
    episodes = []
    for idx, row in enumerate(tags):
        role, cid, _profile, _digest_static = map(str, row)
        check(
            role in ("teacher", "dagger") and cid.startswith("train_"),
            "older examples must be supervised train",
        )
        frame = frames[offsets[idx] : offsets[idx + 1]]
        steps = Result(score=np.empty(0), cpu=0.0, time=0.0, steps=frame)
        if role == "teacher":
            episodes.append(Episode(inputs[idx], teacher=steps, base=base(run, k)))
        else:
            check(np.all(frame["label"] >= 0), "unlabeled history")
            episodes.append(Episode(inputs[idx], rollout=steps))
    return episodes


def setup_baseline(run, k):
    """Collect the original precombat and opener, fixed lag, no Bloodlust."""
    s = run.state["specs"][k]
    inp = run.input
    meta = inp.meta[k]
    cid = next(r["id"] for r in inp.rows["train"][k].values() if r["kind"] == "s1")
    fixed = [Scene(k, cid, n, t) for n, t in ((1, 90), (3, 180), (5, 300))]
    if run.smoke:
        fixed = fixed[:1]
    count = (
        (2 if meta["initial"] else 6) if run.smoke else (10 if meta["initial"] else 20)
    )
    start = [run.next(count) for a in fixed]
    jobs = []
    for a, b in zip(fixed, start):
        jobs.extend(
            [inp.job(a, b, count), inp.job(a, b, count, "teacher", "full_learn")]
        )
    runs = run.run(jobs)
    rows = []
    evidence = []
    rng = np.random.default_rng(start[0])
    for i, a in enumerate(fixed):
        ref, teacher = runs[2 * i : 2 * i + 2]
        check(
            len(teacher.steps) > 0 and teacher.steps["id"].min() == 1,
            "missing S1 trajectory",
        )
        exact = np.array_equal(ref.score, teacher.score)
        if not exact:
            # Distinguish a pre-existing mapping discrepancy from any effect
            # of current instrumentation. Never replace the native reference.
            old = run.run([dataclasses.replace(jobs[2 * i + 1], extended=False)])[0]
            check(
                np.array_equal(old.score, teacher.score),
                "observer altered native combat",
            )
        raw = teacher.steps
        if third(inp.plan):
            check(exact and teacher.mechanism is not None, "teacher observer drift: " + k)
        path = run.out / "s1" / k / f"{i}.npz"
        # Archive an entire fight including forced waits, plus scores for every
        # fight. The balanced sample for optimization is stored separately.
        compact_npz(
            path,
            trajectory=raw[raw["id"] == 1],
            native=ref.score,
            teacher=teacher.score,
            metrics=teacher.metrics,
            **({"mechanism": teacher.mechanism} if teacher.mechanism is not None else {}),
            seed=start[i],
        )
        rows.append(
            (
                "teacher",
                cid,
                supervised_steps(
                    raw[learnable(raw)], max(120, run.memcap // len(fixed)), rng
                ),
            )
        )
        evidence.append(
            dict(
                seed=start[i],
                count=count,
                scene=dataclasses.asdict(a),
                sha=digest(path),
                aligned=bool(exact),
                max_difference=float(abs(teacher.score - ref.score).max()),
                steps=len(raw),
                forced=int(np.sum(~learnable(raw))),
                first=int(raw[0]["a"]),
            )
        )
    if "lineage" in inp.plan:
        folder = inp.root / "bases" / k
        source = dict(origin="carried", previous=inp.plan["lineage"]["parent"])
        prior = inp.plan["lineage"]["records"][k]
        for name in ("v1.rly", "previous.head"):
            check(
                digest(folder / name) == prior["actors"][name],
                "previous policy changed",
            )
        raw = (folder / "v1.rly").read_bytes()
        run.weight(k, "previous.head", (folder / "previous.head").read_bytes())
        s["transferred"] = prior["memory"]
    elif meta["initial"]:
        raw = (inp.root / "bases" / k / "v1.rly").read_bytes()
        source = dict(origin="frozen", previous=meta["initial"]["original_sha"])
    else:
        # These specializations only had under-level historical actors.
        # Fit a replacement first-generation MLP without using those weights.
        x = np.concatenate([r.steps[learnable(r.steps)] for r in runs[1::2]])
        torch.manual_seed(start[0])
        raw, fit = foundation.bootstrap(
            inp.schemas[k], x, run.device, epochs=6 if run.smoke else 50
        )
        source = dict(origin="high_only_bc", **fit)
    run.weight(k, "v1.rly", raw)
    cache(run, k, "s1", rows)
    s["s1"] = dict(baseline=source, reference=evidence)
    s["training"] += count * len(fixed)
    run.commit(
        "s1",
        key=k,
        weight=s["files"]["v1.rly"],
        alignment=sum(int(x["aligned"]) for x in evidence),
    )


def update(run, parents, episodes, tag, seed, steps, lr):
    """One residual MLP and one optimizer stream per spec, trained in independent blocks."""
    # Keep device use bounded, avoiding loading a full 27-spec corpus on a T4.
    cohort = run.state.setdefault("fit_cohort", 4 if run.batch_size <= 384 else 8)
    hashes = {}
    stats = {}
    for j in range(0, len(run.keys), cohort):
        keys = run.keys[j : j + cohort]
        todo = [k for k in keys if tag + ".head" not in run.state["specs"][k]["files"]]
        path = run.out / "training" / f"{tag}-fit-{j}.json"
        if todo:
            check(len(todo) == len(keys), "incomplete model cohort")
            heads, m = run.fit(
                {k: parents[k] for k in keys},
                {k: episodes(k) for k in keys},
                seed,
                steps=steps,
                lr=lr,
            )
            for k, blob in heads.items():
                run.weight(k, tag + ".head", blob)
            save(path, m)
            run.commit("update", tag=tag, keys=keys, metric=digest(path))
        for k in keys:
            hashes[k] = run.state["specs"][k]["files"][tag + ".head"]
        stats[str(j)] = digest(path)
    run.state["artifacts"][tag + "-fit"] = identity(stats)
    run.commit("fit_stage", label=tag, hash=identity(hashes), metric=identity(stats))


def native_scout(run, k):
    """Predict the cost of a two-arm encounter and profile the inherited policy."""
    inp = run.input
    planned = inp.scenes["train"][k]
    keys = list(planned)
    if run.smoke:
        keys = keys[:2] + keys[-4:]
    plans = []
    jobs = []
    banks = {}
    for i, cid in enumerate(keys):
        a = planned[cid]
        row = inp.row(a)
        n = (
            2
            if run.smoke
            else (
                4 if row["kind"] in ("pair", "s1", "anchor") else (4, 14)[(i // 2) % 2]
            )
        )
        if a.takeover:
            n = min(n, 4)
        # Within a matched single-variable intervention share warmup, seed,
        # target and time with its own hero anchor, in both arms.
        group = str(row["hero"]) if row["kind"] in ("pair", "s1", "anchor") else cid
        if group not in banks:
            banks[group] = run.reserve(k, "scout-" + group, n)
        b = banks[group]
        jobs.extend([inp.job(a, b, n), inp.job(a, b, n, "v1")])
        plans.append((cid, b, n))
    return plans, run.submit(jobs)


def configuration_novelty(current, prior):
    """Group-balanced Gower distance to the closest previously supervised character.

    This statistic controls where SimC spends training time. It never enters the
    policy or the score. Fit ranges on the two *training* panels only.
    """
    x = np.asarray(current, np.float64)
    y = np.asarray(prior, np.float64)
    check(
        x.ndim == y.ndim == 2
        and x.shape[1] == y.shape[1] == 656
        and len(x)
        and len(y)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and min(x.min(), y.min()) >= 0.0
        and max(x.max(), y.max()) <= 1.0,
        "invalid active-training features",
    )
    y = np.unique(y, axis=0)
    width = np.ptp(np.concatenate([x, y]), axis=0)
    distances = np.zeros((len(x), len(y)))
    groups = 0
    # Exclude class and spec IDs. Normalize within each family so the number
    # of tree entries cannot drown out stat, item and effect interventions.
    for left, right in ((53, 449), (449, 476), (476, 566), (566, 656)):
        cols = np.flatnonzero(width[left:right] > 1e-6) + left
        if not cols.size:
            continue
        groups += 1
        scale = np.maximum(width[cols], 0.05)
        for i, v in enumerate(x):
            distances[i] += (np.abs(y[:, cols] - v[cols]) / scale).mean(axis=1)
    nearest = distances.min(axis=1) / max(groups, 1)
    return np.minimum(1.0, nearest / max(0.05, float(np.quantile(nearest, 0.9))))


def inherited_support(run, k):
    check(
        run.input.phase == "train" and "dev_lock" not in run.state,
        "late active sampling",
    )
    rows = run.state["specs"][k]["scout"]
    keys = sorted(rows)
    old = run.input.root / "bases" / k / "supervised.npz"
    meta = run.input.plan["lineage"]["records"][k]["memory"]
    check(digest(old) == meta["sha"], "prior replay hash")
    with np.load(old, allow_pickle=False) as prior:
        distances = configuration_novelty(
            [config(run, k, cid) for cid in keys], prior["inputs"]
        )
    for cid, value in zip(keys, distances):
        rows[cid]["novelty"] = float(value)


def finish_scout(run, k, prepared):
    plans, jobs = prepared
    scores = run.join(jobs)
    s = run.state["specs"][k]
    packed = {}
    for i, (cid, b, n) in enumerate(plans):
        ref, pred = scores[2 * i : 2 * i + 2]
        check(ref.score.min() > 0, "empty baseline")
        rel = (pred.score - ref.score) / ref.score.mean()
        m = pred.metrics
        gain = m["gained"].sum(axis=0)
        spill = m["overflow"].sum(axis=0)
        s["scout"][cid] = dict(
            seed=b,
            n=n,
            base=float(ref.score.mean()),
            gain=float(rel.mean()),
            sd=float(rel.std(ddof=1)),
            cpu0=ref.cpu,
            cpu1=pred.cpu,
            waste=float(np.max(spill / np.maximum(1.0, gain + spill))),
            visits=0,
            mistakes=0.0,
            uncertainty=float(rel.std(ddof=1) / math.sqrt(n)),
        )
        packed["p%d" % i] = np.stack([ref.score, pred.score])
    if "lineage" in run.input.plan:
        inherited_support(run, k)
    path = run.out / "training" / ("scout-" + k + ".npz")
    compact_npz(path, configs=np.array([x[0] for x in plans]), **packed)
    s["scout_sha"] = digest(path)
    s["training"] += sum(n for _, _, n in plans)
    run.commit("scout", key=k, sha=s["scout_sha"], coverage=len(plans))


def boot(run):
    from . import cost

    s = run.state
    for k in run.keys:
        if not s["specs"][k].get("s1"):
            setup_baseline(run, k)
    todo = [k for k in run.keys if not s["specs"][k]["scout"]]
    start = clock()
    cpu = run.counts["sim_cpu"]
    # Run the first simulations while the specialist encoders fit.
    # Queues are bounded and each C++ process handles one request at a time.
    todo_now = todo[: min(3, len(todo))]
    pending = {k: native_scout(run, k) for k in todo_now}
    if "s1-fit" not in s["artifacts"]:
        parents = (
            {k: run.model(k, "previous.head").read_bytes() for k in run.keys}
            if "lineage" in run.input.plan
            else initialize(
                run.input.schemas,
                {k: base(run, k) for k in run.keys},
                run.input.plan["features"],
                run.device,
                run.input.plan["nonce"],
            )
        )
        update(
            run,
            parents,
            lambda k: cached(run, k, "s1", run.memcap) + historical(run, k),
            "s1",
            run.input.plan["nonce"] + 5,
            48,
            0.00045 if "lineage" in run.input.plan else 0.0018,
        )
        del parents
    for i, k in enumerate(todo):
        if i + len(todo_now) < len(todo):
            near = todo[i + len(todo_now)]
            pending[near] = native_scout(run, near)
        finish_scout(run, k, pending.pop(k))
    if todo:
        sec = clock() - start
        used = run.counts["sim_cpu"] - cpu
        s["scout_perf"] = dict(seconds=sec, cpu=used, ratio=used / max(0.1, sec))
    s["cost"] = cost.calibrate(run)
    run.advance("generalize")


def enqueue_diverse(run, k):
    inp = run.input
    s = run.state["specs"][k]
    rows = list(s["scout"])
    out = []
    tasks = []
    for i, cid in enumerate(rows):
        a = inp.scenes["train"][k][cid]
        kind = inp.row(a)["kind"]
        # Query at states actually visited by a learned policy. Include every
        # sampled kit, both hero paths and every intervention without a grid.
        n = 1 if run.smoke else (2 if kind in ("pair", "s1", "anchor") else 3)
        if not run.smoke and k in LEADS and kind == "sobol":
            n += 1
        role = "s1"
        b = run.reserve(k, "dagger-" + cid, n)
        out.append((cid, b, n, role))
        tasks.append(inp.job(a, b, n, role, "dagger", queries=10))
        tasks.append(inp.job(a, b, n, "teacher", "learn"))
    return out, run.submit(tasks)


def finish_diverse(run, k, prepared):
    cases, f = prepared
    runs = run.join(f)
    s = run.state["specs"][k]
    rng = np.random.default_rng(cases[0][1])
    buf = []
    total = 0
    mix = []
    visited = 0
    for i, (cid, seed, n, label) in enumerate(cases):
        learner, expert = runs[2 * i : 2 * i + 2]
        visited += len(learner.steps)
        labeled = learner.steps[learner.steps["label"] >= 0]
        if len(labeled):
            buf.append(("dagger", cid, labeled.copy()))
            total += len(labeled)
            s["scout"][cid]["mistakes"] = float(
                np.mean(disagreement(labeled))
            )
        teach = supervised_steps(
            expert.steps, max(48 if k in FOCUS else 18, run.memcap // max(1, len(cases))), rng
        )
        if len(teach):
            buf.append(("teacher", cid, teach))
        mix.append(
            dict(
                cid=cid,
                seed=seed,
                count=n,
                actor=label,
                queried=int(learner.metrics["queries"].sum()),
                legal=len(labeled),
                labels_with_aim=int((labeled["label_cast"] >= 0).sum()) if "label_cast" in labeled.dtype.names else 0,
                teacher=len(expert.steps),
            )
        )
    check(visited > 0, k + " missing decisions")
    if not total:
        s["label_warning"] = "no legal expert correction in initial pass"
    cache(run, k, "diverse", buf)
    file = run.out / "training" / ("contexts-" + k + ".json")
    save(file, mix)
    s["labels"] = total
    s["training"] += sum(x[2] for x in cases)
    run.commit(
        "s2-s5",
        key=k,
        queries=sum(x["queried"] for x in mix),
        labels=total,
        teacher=sum(x["teacher"] for x in mix),
        qa=digest(file),
    )


def priorities(r):
    """Keep an exploration floor. Regression is measured at identical training anchors."""
    d = r["scout"]
    names = sorted(d)
    center = float(np.median([v["gain"] for v in d.values()]))
    changes = {}
    if "transfer_vec" in r:
        check(
            len(r["gauge"]) == len(r["vector"]) == len(r["transfer_vec"]),
            "transfer panel mismatch",
        )
        changes = {
            cid: before - now
            for cid, before, now in zip(r["gauge"], r["transfer_vec"], r["vector"])
        }
    probs = []
    for name in names:
        row = d[name]
        confidence = 0.025**2 / (0.025**2 + row["uncertainty"] ** 2)
        mean = confidence * row["gain"] + (1 - confidence) * center
        need = (
            0.2
            + min(3, max(0.0, (0.005 - mean) / 0.028))
            + 0.82 * min(2.0, row["uncertainty"] / 0.022)
            + 0.7 * row["mistakes"]
        )
        if "novelty" in row:
            # The absolute gain already detects weak rotations. This separate
            # signal also covers a formerly strong anchor that lost ground.
            decline = min(1.0, max(0.0, changes.get(name, 0.0) - 0.0025) / 0.025)
            need += 0.55 * row["novelty"] + 0.8 * decline
        probs.append(need / math.sqrt(1 + 0.4 * row["visits"]))
    p = np.array(probs)
    p = 0.82 * p / p.sum() + 0.18 / len(p)
    return names, p


def active(run, key, n, seed):
    """Uncertain and weak configurations receive priority without starving others."""
    check(
        run.input.phase == "train" and "dev_lock" not in run.state,
        "active sampling after training",
    )
    names, p = priorities(run.state["specs"][key])
    rng = np.random.default_rng(seed)
    selected = []
    for h in (0, 1):
        ids = [
            i
            for i, k in enumerate(names)
            if run.input.rows["train"][key][k]["hero"] == h
        ]
        if ids and len(selected) < n:
            selected.append(int(rng.choice(ids, p=p[ids] / p[ids].sum())))
    p[selected] = 0
    if len(selected) < min(n, len(names)):
        selected += list(
            map(
                int,
                rng.choice(
                    len(names),
                    min(n, len(names)) - len(selected),
                    p=p / p.sum(),
                    replace=False,
                ),
            )
        )
    return [names[i] for i in selected]


def generalize(run):
    s = run.state
    missing = [k for k in run.keys if "diverse" not in s["specs"][k]["evidence"]]
    pending = None
    for i, key in enumerate(missing):
        prepared = pending or enqueue_diverse(run, key)
        # Two specializations, not the entire corpus, can reside in the RAM queue.
        pending = enqueue_diverse(run, missing[i + 1]) if i + 1 < len(missing) else None
        finish_diverse(run, key, prepared)
        del prepared
    if "bc-fit" not in s["artifacts"]:

        def replay(k):
            return (
                cached(run, k, "s1", max(run.memcap // 3, 100))
                + cached(run, k, "diverse", run.memcap * 2)
                + historical(run, k)
            )

        parents = {k: run.model(k, "s1.head").read_bytes() for k in run.keys}
        update(
            run,
            parents,
            replay,
            "bc",
            run.input.plan["nonce"] + 911,
            110 if third(run.input.plan) else 74,
            0.00055 if "lineage" in run.input.plan else 0.0012,
        )
    run.advance("select")
