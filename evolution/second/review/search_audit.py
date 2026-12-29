"""Recompute the training search and seed ledger from archived arrays only.

This file does not import any optimizer or control selection routines. It
cannot open a development or test score array. Its sole output is evidence.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

import numpy as np

from ..design import RANGES, check, digest, read


def agree(x, y, name):
    check(math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-8), "search audit " + name)


def score(v):
    return float(np.average(v) + 0.16 * np.percentile(v, 20) + 0.035 * np.min(v))


def paired_delta(z, base, new):
    check(
        z.shape == base.shape == new.shape and np.isfinite(z).all() and np.min(z) > 0, "training control"
    )
    d = (new - base) / np.maximum(z.mean(1)[:, None], 1.0)
    mu = d.mean(1)
    sd = d.std(1, ddof=1) / (d.shape[1] ** 0.5)
    pre = base.mean(1) / z.mean(1) - 1
    post = pre + mu
    err = np.sqrt((sd**2).sum()) / len(sd)
    return dict(
        pairs=d.size,
        changed=int((new != base).sum()),
        effect=float(mu.mean()),
        worst=float(min(mu)),
        regressions=int(((mu < -0.002) & (mu + 2.1 * sd < 0)).sum()),
        merit=score(post) - score(pre) - 0.20 * err,
        se=float(err),
        pre=float(np.mean(pre)),
        post=float(np.mean(post)),
    )


def audit_round(directory, k, number, vec, history, files):
    meta = read(directory / f"{number:04d}.json")
    params = meta["settings"]
    f = directory / f"{number:04d}.npz"
    check(digest(f) == meta["scores"], "generation payload changed")
    with np.load(f, allow_pickle=False) as z:
        board = z["screen"]
        names = list(map(str, z["order"]))
        post = z["confirm"]
    check(
        len(names) == len(set(names))
        and set(names) == set(meta["candidates"])
        and board.shape == (2 + len(names), len(meta["screen"]), params["n"]),
        "incorrect screening dimensions",
    )
    outcomes = {}
    for i, name in enumerate(names, 2):
        outcomes[name] = paired_delta(board[0], board[1], board[i])
        for field, a in outcomes[name].items():
            agree(a, meta["candidates"][name][field], "screening " + k + " " + field)
    best = max(names, key=lambda key: outcomes[key]["merit"])
    check(best == meta["winner"], "winner changed")
    trial = outcomes[best]
    update = trial["changed"] > 1 and trial["effect"] > 0 and trial["merit"] > 0
    check(
        update == (meta["confirm"] is not None) == bool(len(meta["second"])) == bool(post.size),
        "second stage skipped",
    )
    accepted = False
    status = "screen"
    if update:
        check(post.shape == (3, len(meta["second"]), params["confirm_n"]), "incorrect confirmation size")
        c = paired_delta(post[0], post[1], post[2])
        for field, a in c.items():
            agree(a, meta["confirm"][field], "confirmation " + k + " " + field)
        valid = c["effect"] > 0 and c["regressions"] == 0
        check(valid == (meta["gauge"] is not None), "regression panel mismatch")
        if c["effect"] <= 0:
            status = "nonpositive_confirm"
        elif c["regressions"]:
            status = "confirm_regression"
        elif c["effect"] <= max(0.00006, 0.9 * c["se"]):
            status = "noisy"
        elif c["changed"] < 3:
            status = "few_changes"
        elif c["merit"] <= 0:
            status = "confirm_tail"
        else:
            candidate = np.asarray(meta["gauge"])
            check(
                candidate.shape == vec.shape and np.isfinite(candidate).all(), "invalid sentinel panel"
            )
            if candidate.mean() <= vec.mean() or score(candidate) <= score(vec):
                status = "retained"
            elif np.percentile(candidate, 20) < np.percentile(vec, 20) - 0.0025:
                status = "guard_p20"
            elif np.min(candidate) < np.min(vec) - 0.006:
                status = "guard_min"
            else:
                accepted = True
                status = "promoted"
                vec = candidate
    if accepted:
        check(files[history["actor"]] == meta["candidates"][best]["sha"], "wrong promoted head")
    check(
        accepted == meta["accepted"] == history["accepted"] and meta["actor"] == history["actor"],
        f"invalid promotion {k} {number}",
    )
    for label, r in [("retained", vec.mean()), ("worst", vec.min()), ("effect", trial["effect"])]:
        agree(meta[label], r, label)
        agree(history[label], r, label)
    check(meta["fit"]["episodes"] == params["rolls"] * len(meta["seen"]), "PPO episodes")
    return vec, meta, status


def validate_train(out: Path, state, protocol):
    low, high = RANGES["smoke" if protocol["dry"] else "train"]
    intervals = []
    result = {}

    def reserve(base, n, k, name):
        # Training always reserves two integers per iteration, even where
        # no native prefix is needed. Warmup occupies the leading number.
        final = base + 2 * n
        check(low <= base < final < high, "invalid training reservation")
        intervals.append((int(base), int(final), k, name))

    initial = {}
    contexts = {}
    for i in range(state["serial"]):
        row = read(out / "log" / f"{i:06d}.json")
        if row["action"] == "initial_selection":
            initial[row["key"]] = row["sha"]
        if row["action"] == "s2-s5":
            contexts[row["key"]] = row["qa"]
    for k, st in state["specs"].items():
        labels = {}
        counter = Counter()
        party = {v["scene"]["cid"]: v for v in protocol["scenarios"]["train"][k]}
        for j, x in enumerate(st["s1"]["reference"]):
            reserve(x["seed"], x["count"], k, "s1")
            with np.load(out / "s1" / k / f"{j}.npz", allow_pickle=False) as z:
                check(
                    len(z["native"]) == len(z["teacher"]) == x["count"]
                    and bool(x["aligned"]) == np.array_equal(z["native"], z["teacher"])
                    and int(z["seed"]) == x["seed"],
                    "opener scores",
                )
                t = z["trajectory"]
                check(
                    (t["id"] == 1).all() and np.all((t["mask"] >> t["a"].astype("u8")) & 1),
                    "illegal S1 action",
                )
        f = out / "training" / f"contexts-{k}.json"
        check(digest(f) == contexts[k], "demonstration receipts")
        for context in read(f):
            reserve(context["seed"], context["count"], k, "diverse")
        path = out / "training" / (k + "-initial.json")
        check(digest(path) == initial[k], "initial regression receipt")
        starting = read(path)
        bank = st["scout"]
        shared = {}
        scout = {}
        with np.load(out / "training" / f"scout-{k}.npz", allow_pickle=False) as z:
            for i, cid in enumerate(z["configs"]):
                row = bank[cid]
                matrix = z[f"p{i}"]
                check(matrix.shape == (2, row["n"]) and np.min(matrix[0]) > 0, "scout size")
                agree(row["base"], matrix[0].mean(), "scout reference")
                scout[cid] = matrix[1].mean() / matrix[0].mean() - 1
                p = party[cid]
                matches = p["kind"] in ("s1", "anchor", "pair")
                key = ("hero", p["hero"]) if matches else ("profile", cid)
                origin = (row["seed"], row["n"])
                if key in shared:
                    check(matches and shared[key] == origin, "unexpected paired-seed reuse")
                else:
                    reserve(*origin, k, "scout")
                    shared[key] = origin
        check(st["gauge"] == starting["scenes"], "fixed panel changed")
        prev = np.array([scout[cid] for cid in st["gauge"]])
        np.testing.assert_allclose(starting["initial"], prev, atol=1e-12)
        win = st["history"][0]
        arr = np.array(starting["gains"])
        if "transfer_vec" in st:
            check(
                "lineage" in protocol
                and "previous" in starting["choices"]
                and np.array_equal(
                    st["transfer_vec"], arr[:, starting["choices"].index("previous")]
                )
                and all(0 <= r["novelty"] <= 1 for r in st["scout"].values()),
                "transfer controls mismatch",
            )
        first = max(range(arr.shape[1]), key=lambda col: score(arr[:, col]))
        check(
            starting["choices"][first] == starting["selected"]
            and starting["selected"] + ".head" == win["actor"]
            and starting["digest"] == st["files"][win["actor"]],
            "starting champion mismatch",
        )
        vec = arr[:, first]
        agree(win["retained"], vec.mean(), "initial panel")
        agree(win["v1"], prev.mean(), "fixed reference")
        for number, hist in enumerate(st["history"][1:], 1):
            vec, meta, status = audit_round(out / "generations" / k, k, number, vec, hist, st["files"])
            for field, n_field in (("seen", "rolls"), ("screen", "n"), ("second", "confirm_n")):
                for draw in meta[field]:
                    reserve(draw["seed"], meta["settings"][n_field], k, field)
            counter["candidates"] += len(meta["candidates"])
            counter["screen_pairs"] += meta["pairs"] * len(meta["candidates"])
            counter["rechecks"] += int(bool(meta["confirm"]))
            counter["rechecked_pairs"] += (meta["confirm"] or {}).get("pairs", 0)
            counter["sentinels"] += int(meta["gauge"] is not None)
            counter["promoted"] += int(meta["accepted"])
            counter["ppo"] += meta["fit"]["episodes"]
            counter["steps"] += meta["fit"]["policy_steps"]
            counter["rollouts"] += len(meta["seen"])
            labels[str(number)] = status
        np.testing.assert_allclose(st["vector"], vec, atol=1e-12)
        agree(counter["promoted"], st["accepted"], "total acceptances")
        result[k] = dict(counts=dict(counter), reasons=labels)
    ordered = sorted(intervals)
    check(all(a[1] < b[0] for a, b in zip(ordered, ordered[1:])), "overlapping unpaired train seeds")
    check(ordered[-1][1] < state["next_seed"], "incomplete allocator")
    total = sum((Counter(v["counts"]) for v in result.values()), Counter())
    reasons = Counter(v for r in result.values() for v in r["reasons"].values())
    return dict(
        training_blocks=len(intervals),
        latest=ordered[-1][1],
        total=dict(total),
        reasons=dict(reasons),
        specs=result,
    )
