"""Development-free S6. All search, regression sentinels and labels here are training data."""

from __future__ import annotations
import dataclasses, hashlib, math
import numpy as np
from .learner import Episode, cross, mutate, initialize
from .training import cached, base, active, config, cache, select_steps, historical, disagreement
from .design import check, digest, save, atomic, encounter, focus_seed, FOCUS, LEADS, third
from .runtime import compact_npz, clock
from . import cost


def merit(vector):
    return float(
        np.mean(vector) + 0.16 * np.quantile(vector, 0.20) + 0.035 * np.min(vector)
    )


def anchor_rows(run, k):
    s = run.state["specs"][k]
    return [(run.input.scenes["train"][k][cid], s["scout"][cid]) for cid in s["gauge"]]


def gauge(run, k, paths):
    rows = anchor_rows(run, k)
    jobs = [
        run.input.job(a, e["seed"], e["n"], "candidate", head=p)
        for a, e in rows
        for p in paths
    ]
    start = clock()
    out = run.run(jobs)
    wall = clock() - start
    z = np.array(
        [
            r.score.mean() / row["base"] - 1
            for (_, row), i in zip(rows, range(len(rows)))
            for r in out[i * len(paths) : (i + 1) * len(paths)]
        ],
        dtype=float,
    ).reshape(len(rows), -1)
    return z, wall, sum(r.cpu for r in out)


def starting_pool(run):
    s = run.state
    parents = initialize(
        run.input.schemas,
        {k: base(run, k) for k in run.keys},
        run.input.plan["features"],
        run.device,
        run.input.plan["nonce"],
    )
    for key in run.keys:
        st = s["specs"][key]
        if st["champion"]:
            continue
        by_kind = {}
        for cid in st["scout"]:
            kind = run.input.rows["train"][key][cid]["kind"]
            by_kind.setdefault(kind, []).append(cid)
        rng = np.random.default_rng(focus_seed(key, "guard"))
        ids = []
        for kind, names in by_kind.items():
            take = min(
                len(names),
                {"s1": 1, "anchor": 1, "pair": 4, "lhs": 7, "sobol": 7}.get(kind, 4),
            )
            ids.extend(sorted(map(str, rng.choice(names, size=take, replace=False))))
        st["gauge"] = ids
        if third(run.input.plan) and key in FOCUS and not run.smoke:
            # Keep dynamic and fixed anchors at both hero trees, including
            # rare wave scenes that an unconstrained random gauge may miss.
            bank = run.input.scenes["train"][key]
            for h in range(2):
                for dynamic in (False, True):
                    options = [cid for cid in st["scout"] if
                               bool(bank[cid].waves) == dynamic and
                               run.input.row(bank[cid])["hero"] == h and
                               run.input.row(bank[cid])["kind"] in ("lhs", "sobol")]
                    if options and not set(ids).intersection(options):
                        ids.append(str(rng.choice(options)))
        roles = ["bc", "s1"]
        if "lineage" in run.input.plan:
            roles.insert(0, "previous")
        matrix, wall, cpu = gauge(
            run, key, [run.model(key, t + ".head") for t in roles]
        )
        cost.calibrate_heads(
            run,
            key,
            [(a, x["n"]) for a, x in anchor_rows(run, key) for t in roles],
            cpu,
        )
        old = np.asarray([x["gain"] for _, x in anchor_rows(run, key)])
        # A conservative anchor interpolates with the exact, frozen old MLP.
        origin = (
            run.model(key, "previous.head").read_bytes()
            if "lineage" in run.input.plan
            else parents[key]
        )
        new_best = max(
            (i for i, t in enumerate(roles) if t != "previous"),
            key=lambda i: merit(matrix[:, i]),
        )
        damped = cross(
            origin, run.model(key, roles[new_best] + ".head").read_bytes(), 0.14
        )
        run.weight(key, "damped.head", damped)
        extra, spent, cpu2 = gauge(run, key, [run.model(key, "damped.head")])
        matrix = np.column_stack([matrix, extra])
        roles.append("damped")
        index = max(range(len(roles)), key=lambda i: merit(matrix[:, i]))
        st["champion"] = roles[index] + ".head"
        st["vector"] = matrix[:, index].tolist()
        st["reference_vec"] = old.tolist()
        if "previous" in roles:
            st["transfer_vec"] = matrix[:, roles.index("previous")].tolist()
        st["history"].append(
            dict(
                generation=0,
                actor=st["champion"],
                retained=float(matrix[:, index].mean()),
                worst=float(matrix[:, index].min()),
                v1=float(old.mean()),
                elapsed=run.elapsed(),
                accepted=False,
            )
        )
        st["gauge_cost"] = [wall + spent, cpu + cpu2]
        file = run.out / "training" / (key + "-initial.json")
        save(
            file,
            dict(
                scenes=ids,
                choices=roles,
                gains=matrix.tolist(),
                initial=old.tolist(),
                selected=roles[index],
                digest=st["files"][st["champion"]],
            ),
        )
        run.commit("initial_selection", key=key, sha=digest(file))
    measured = sum(x["gauge_cost"][1] for x in s["specs"].values()) / max(
        0.01, sum(x["gauge_cost"][0] for x in s["specs"].values())
    )
    s["cost"]["cores"] = max(
        0.25 * run.workers,
        min(float(run.workers), measured * 0.75 + s["cost"]["cores"] * 0.25),
    )
    s.update(cost.plan_phases(run))
    s["fit_start"] = run.elapsed()
    run.advance("evolve")


def duel_stats(candidate, parent, ref):
    # The same random number appears exactly once within an arm and duel.
    delta = (candidate - parent) / np.maximum(ref.mean(axis=1, keepdims=True), 1.0)
    q = delta.mean(axis=1)
    se = delta.std(axis=1, ddof=1) / np.sqrt(delta.shape[1])
    uncertainty = float(np.linalg.norm(se) / len(q))
    changed = int(np.count_nonzero(delta))
    before = (parent.mean(axis=1) / ref.mean(axis=1)) - 1
    after = before + q
    return dict(
        pre=float(before.mean()),
        post=float(after.mean()),
        effect=float(q.mean()),
        se=uncertainty,
        changed=changed,
        pairs=delta.size,
        worst=float(q.min()),
        regressions=int(np.sum((q < -0.002) & (q + 2.1 * se < 0))),
        merit=merit(after) - merit(before) - 0.20 * uncertainty,
    )


def decide(scout, confirmation, old, fresh):
    """Promotion requires two distinct paired experiments plus an unchanged-seed panel."""
    return bool(
        scout["effect"] > 0
        and confirmation["effect"] > max(0.00006, 0.9 * confirmation["se"])
        and confirmation["merit"] > 0
        and confirmation["changed"] >= 3
        and not confirmation["regressions"]
        and np.mean(fresh) > np.mean(old)
        and merit(fresh) > merit(old)
        and np.quantile(fresh, 0.2) >= np.quantile(old, 0.2) - 0.0025
        and np.min(fresh) >= np.min(old) - 0.006
    )


def slots(run, k, number, seed, *, challenge=False):
    st = run.state["specs"][k]
    inputs = run.input
    choices = active(run, k, number, seed)
    rng = np.random.default_rng(seed + 11)
    if challenge:
        # Include fresh train-domain schedule coverage as a guard. Never draw
        # a holdout gear, even for an apparent promotion.
        pool = sorted(set(st["scout"]) - set(choices))
        count = min(len(pool), len(choices) // 2)
        choices[:count] = list(map(str, rng.choice(pool, count, replace=False)))
    rows = []
    for i, cid in enumerate(choices):
        reserve = (i + st["generation"]) % 6
        flow = reserve in ((1, 4) if k in FOCUS else (4,))
        if rng.random() < 0.32 and not challenge and not flow:
            a = inputs.scenes["train"][k][cid]
        else:
            a = encounter(
                k,
                cid,
                i + st["generation"],
                seed,
                flow=flow,
                continuous=(i + seed) % 4 == 2,
            )
        if a.takeover and sum(bool(s.takeover) for s in rows) >= max(1, number // 8):
            a = dataclasses.replace(a, takeover=0)
        rows.append(a)
    return rows


def stage_games(run, k, scenes, paths, n):
    batches = [(a, run.next(n)) for a in scenes]
    futures = run.submit(
        [
            run.input.job(a, b, n, "native" if p is None else "candidate", head=p)
            for a, b in batches
            for p in paths
        ]
    )
    return batches, futures


def vector(run, jobs, count):
    data = run.join(jobs)
    return (
        np.stack([r.score for r in data])
        .reshape(-1, count, len(data[0].score))
        .transpose(1, 0, 2)
        .copy()
    )


def compare(run, batches, paths, n, pre):
    before = vector(run, pre, 2)
    variants = vector(
        run,
        run.submit(
            [
                run.input.job(a, seed, n, "candidate", head=p)
                for a, seed in batches
                for p in paths
            ]
        ),
        len(paths),
    )
    return np.concatenate([before, variants])


def perturb_pair(raw, episodes, rng, rate, sigma):
    """Antithetic policy-space ES on burst and contested action rows.

    Learn the eligible rows from true cooldown observations, disagreement and
    exploration coverage. Never use the name of a skill as a reward signal.
    """
    from .learner.model import Residual
    import torch

    plus, minus = Residual.load(raw), Residual.load(raw)
    m = plus.header[1]
    choices = np.zeros(m)
    conflict = np.zeros(m)
    cd = np.zeros(m)
    for ep in episodes:
        q = ep.steps
        if not len(q):
            continue
        choices += np.sum((q["mask"][:, None] >> np.arange(m, dtype="u8")) & 1, axis=0)
        for f in ("label", "a"):
            idx = q[f][(q["label"] >= 0) & disagreement(q)]
            if len(idx):
                conflict += np.bincount(idx, minlength=m)
        n = min(32, m)
        cd[:n] = np.maximum(cd[:n], q["z"][:, 66:192:4][:, :n].max(axis=0))
    legal = np.flatnonzero(choices > 0)
    if not len(legal):
        legal = np.arange(m)
    weights = (
        0.35 + np.minimum(2.8, np.log1p(conflict)) + np.minimum(2.5, cd / 35)
    ) / np.maximum(1.0, choices) ** 0.10
    probs = weights[legal] / weights[legal].sum()
    rows = rng.choice(
        legal, max(1, int(rng.binomial(len(legal), rate))), replace=False, p=probs
    )
    with torch.no_grad():
        for i in rows:
            j = int(i)
            shift = float(rng.normal(0, sigma / 4))
            delta = rng.normal(0, sigma / 16, size=48).astype("f4")
            delta[rng.random(48) > 0.24] = 0
            target_shift = None
            if plus.target_seen[j]:
                target_shift = torch.from_numpy(
                    rng.normal(0, sigma / (8 * math.sqrt(24)), size=24).astype("f4"))
            for scale, model in ((1.0, plus), (-1.0, minus)):
                model.output.bias[j] += shift * scale
                model.output.weight[j] += torch.from_numpy(delta * scale)
                if target_shift is not None:
                    model.target_skill[j] += scale * target_shift
    return plus.dump(), minus.dump(), rows.tolist()


def make_children(run, k, champion, trained, rng, st, dagger):
    r = st["rate"]
    sigma = st["radius"]
    a = run.model(k, "bc.head" if st["generation"] % 2 else "s1.head").read_bytes()
    blend = cross(champion, trained, 0.35)
    cross_parent = cross(trained, a, float(rng.uniform(0.1, 0.45)))
    plus, minus, rows = perturb_pair(champion, dagger, rng, r, sigma)
    options = dict(
        ppo=trained,
        damped=blend,
        cross=cross_parent,
        es_plus=plus,
        es_minus=minus,
        mixed=mutate(blend, int(rng.integers(2**42)), rate=r, radius=sigma * 0.65),
    )
    if k in FOCUS and third(run.input.plan):
        # Keep the incumbent's skill policy unchanged in one complete-fight
        # comparison. No branches at individual states, no reward shaping.
        from .learner.model import Residual
        import torch
        candidate = Residual.load(trained)
        if candidate.target_seen.any():
            current = Residual.load(champion)
            with torch.no_grad():
                current.target_context.load_state_dict(candidate.target_context.state_dict())
                current.target_skill.copy_(candidate.target_skill)
                current.set_target_gate(candidate.target_seen)
            options["aim"] = current.dump()
    results = {}
    hashes = {hashlib.sha256(champion).hexdigest()}
    for name, data in options.items():
        h = hashlib.sha256(data).hexdigest()
        if h in hashes:
            continue
        hashes.add(h)
        path = run.out / "scratch" / k / (name + ".head")
        atomic(path, data)
        results[name] = path
    check(len(results) >= 2, "no distinct candidates")
    return results, rows


def balanced_steps(steps, cap, rng):
    """Subsample within fights so short suffixes cannot disappear from PPO."""
    if len(steps) <= cap:
        return steps
    groups = np.split(steps, np.flatnonzero(np.diff(steps["id"])) + 1)
    return np.concatenate(
        [select_steps(x, max(1, cap // len(groups)), rng) for x in groups]
    )


def iteration(run, k):
    begin = clock()
    s = run.state
    st = s["specs"][k]
    number = st["generation"] + 1
    seed = s["next_seed"]
    rng = np.random.default_rng(seed)
    incumbent = run.model(k, st["champion"])
    champion = incumbent.read_bytes()
    check(digest(incumbent) == st["files"][st["champion"]], "altered historical champion")
    # A rejected proposal cannot replace the champion. Let an exploratory
    # policy learn for several successive generations before restarting,
    # so a still-untrained aim head can collect genuinely on-policy casts.
    learn_from = st["champion"]
    if third(run.input.plan) and st["stale"] and "learner" in st:
        if st["stale"] % 6 in (1, 2, 3, 4):
            learn_from = st["learner"]
        elif st["stale"] % 6 == 5:
            learn_from = "bc.head"
    path = run.model(k, learn_from)
    check(digest(path) == st["files"][learn_from], "altered learner")
    parent = path.read_bytes()
    spec = cost.volume(run, k)
    scene_list = slots(run, k, spec["contexts"], seed)
    temp = round(
        min(1.35, 0.72 + 0.08 * min(6, st["stale"]) + rng.uniform(0.0, 0.11)), 4
    )
    requests = []
    jobs = []
    for a in scene_list:
        b = run.next(spec["rolls"])
        requests.append((a, b))
        for method in ("learn", "dagger"):
            jobs.append(
                run.input.job(
                    a,
                    b,
                    spec["rolls"],
                    "candidate",
                    method,
                    temperature=temp if method == "learn" else 0.0,
                    head=path,
                )
            )
    jobs = run.submit(jobs)
    # GPU fit and the CPU evaluation of the incumbent use independent streams.
    challenges = slots(run, k, spec["tests"], seed + 123)
    batches, pre = stage_games(run, k, challenges, [None, incumbent], spec["n"])
    memory = cached(run, k, "diverse", min(run.memcap, 2900 if k in LEADS else 1500)) + cached(
        run, k, "s1", min(run.memcap, 320)
    )
    if "lineage" in run.input.plan:
        memory.extend(historical(run, k))
    old = sorted(n for n in st["evidence"] if n.startswith("dagger"))
    if old:
        index = "dagger" + str(number - 1)
        if index in old:
            memory.extend(cached(run, k, index, 440))
        rest = [n for n in old if n != index]
        if rest:
            memory.extend(cached(run, k, str(rng.choice(rest)), 220))
    results = run.join(jobs)
    recent = []
    onpolicy = []
    max_episode = max(128, run.memcap * 2 // len(requests))
    for i, (scene, b) in enumerate(requests):
        rollout, dagger = results[i * 2 : i * 2 + 2]
        # The unperturbed greedy DAgger rollout already is the paired PPO
        # control. Discard its steps here and never train on a counterfactual.
        control = dataclasses.replace(dagger, steps=None)
        # Every trajectory uses its own complete combat return even when the
        # optimization batch subsamples dense decision points.
        rollout.steps = balanced_steps(rollout.steps, max_episode, rng)
        onpolicy.append(
            Episode(
                config(run, k, scene.cid),
                rollout=rollout,
                control=control,
                temperature=temp,
            )
        )
        acts = dagger.steps[dagger.steps["label"] >= 0].copy()
        if len(acts):
            recent.append(("dagger", scene.cid, acts))
            memory.append(
                Episode(
                    config(run, k, scene.cid),
                    rollout=dataclasses.replace(dagger, steps=acts),
                )
            )
        r = st["scout"][scene.cid]
        r["visits"] += 1
        if len(acts):
            r["mistakes"] = 0.5 * r["mistakes"] + 0.5 * float(
                np.mean(disagreement(acts))
            )
    if recent:
        cache(run, k, "dagger" + str(number), recent)
    st["labels"] += sum(len(a[2]) for a in recent)
    rate = st["rate"]
    radius = st["radius"]
    new, metrics = run.fit(
        {k: parent},
        {k: memory + onpolicy},
        seed,
        lr=min(0.0015, 0.00038 * (1 + 0.23 * st["stale"])),
        steps=spec["steps"],
    )
    st["learner"] = f"learn-{number:04d}.head"
    run.weight(k, st["learner"], new[k])
    children, es_rows = make_children(run, k, champion, new[k], rng, st, results[1::2])
    data = compare(run, batches, list(children.values()), spec["n"], pre)
    trial = {
        name: dict(duel_stats(v, data[1], data[0]), sha=digest(children[name]))
        for name, v in zip(children, data[2:])
    }
    label = max(trial, key=lambda x: trial[x]["merit"])
    top = trial[label]
    confirmation = None
    other = []
    validation = []
    candidate_gauge = None
    promoted = False
    if top["changed"] > 1 and top["effect"] > 0 and top["merit"] > 0:
        scenes = slots(run, k, spec["rechecks"], seed + 307, challenge=True)
        other, full = stage_games(
            run, k, scenes, [None, incumbent, children[label]], spec["confirm_n"]
        )
        validation = vector(run, full, 3)
        confirmation = duel_stats(validation[2], validation[1], validation[0])
        if confirmation["effect"] > 0 and not confirmation["regressions"]:
            fresh = gauge(run, k, [children[label]])[0][:, 0]
            promoted = decide(top, confirmation, st["vector"], fresh)
            candidate_gauge = fresh.tolist()
    before = st["champion"]
    if promoted:
        name = f"elite-{number:04d}.head"
        run.weight(k, name, children[label].read_bytes())
        st.update(
            champion=name,
            vector=candidate_gauge,
            accepted=st["accepted"] + 1,
            stale=0,
            rate=max(0.07, rate * 0.81),
            radius=max(0.10, radius * 0.80),
        )
    else:
        st.update(
            stale=st["stale"] + 1,
            rate=min(0.58, rate * 1.15 + 0.018),
            radius=min(1.48, radius * 1.18),
        )
        if st["stale"] % 6 == 0:
            st["radius"] = max(0.17, st["radius"] * 0.31)
    st["last_signal"] = top["effect"]
    for i, (a, b) in enumerate(batches):
        r = st["scout"][a.cid]
        r["visits"] += 1
        reward = (
            data[2 + list(children).index(label) if promoted else 1, i] - data[0, i]
        ) / max(1.0, data[0, i].mean())
        r["gain"] = float(0.60 * r["gain"] + 0.40 * reward.mean())
        r["uncertainty"] = float(reward.std(ddof=1) / math.sqrt(len(reward)))
    prefix = run.out / "generations" / k / f"{number:04d}"
    compact_npz(
        prefix.with_suffix(".npz"),
        screen=data,
        confirm=np.asarray(validation),
        order=np.array(list(children)),
    )
    row = dict(
        generation=number,
        actor=st["champion"],
        previous=before,
        learning_parent=learn_from,
        learning_result=st["learner"],
        rollout_sha=st["files"][learn_from],
        learner_sha=st["files"][st["learner"]],
        train_cpu=run.counts[k + "/train_cpu"],
        v1=float(np.mean(st["reference_vec"])),
        retained=float(np.mean(st["vector"])),
        worst=float(min(st["vector"])),
        accepted=promoted,
        winner=label,
        effect=top["effect"],
        confirm=confirmation,
        rate=rate,
        radius=radius,
        elapsed=run.elapsed(),
        time=clock() - begin,
        es_rows=es_rows,
        pairs=top["pairs"],
    )
    encode_rows = lambda rows: [
        dict(scene=dataclasses.asdict(a), seed=b) for a, b in rows
    ]
    save(
        prefix.with_suffix(".json"),
        dict(
            **row,
            settings=spec,
            seed=seed,
            temp=temp,
            fit=metrics,
            candidates=trial,
            seen=encode_rows(requests),
            screen=encode_rows(batches),
            second=encode_rows(other),
            scores=digest(prefix.with_suffix(".npz")),
            gauge=candidate_gauge,
        ),
    )
    st["generation"] = number
    st["history"].append(row)
    adjusted = row["time"] / max(0.22, spec["volume"])
    st["gen_time"] = 0.68 * st.get("gen_time", adjusted) + 0.32 * adjusted
    s["generations"] += 1
    run.commit(
        "evolve",
        key=k,
        number=number,
        promoted=promoted,
        leader=st["files"][st["champion"]],
        proof=digest(prefix.with_suffix(".json")),
    )


def evolution(run):
    while True:
        k = cost.choose_next(run)
        if k is None:
            break
        iteration(run, k)
    for k, st in run.state["specs"].items():
        check(st["generation"] >= 1, "missing generation")
        run.weight(k, "leader.head", run.model(k, st["champion"]).read_bytes())
    run.advance("freeze_dev")
