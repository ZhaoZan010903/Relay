"""Measure training support in saved supervised decisions, independently of DPS.

Only per-campaign training replay blocks enter this calculation. PPO trajectories,
earlier campaign histories, unlabelled actions, and forced steps are not assumed
to have the same distribution. This audit uses no scoring or rollout code.
"""

from __future__ import annotations

from collections import Counter
import numpy as np
from ..bridge.engine import dtype, legacy_dtype, validate_targets
from ..design import check, digest, read, third

SIGNALS = (
    "haste_change",
    "cooldown",
    "cast",
    "channel",
    "dot",
    "in_flight",
    "pet",
    "resource_cap",
    "overflow",
    "lust",
    "buff",
    "history",
    "multi",
)


def signals(z, history):
    # Nonzero observations only. Zero may mean a missing, inactive or unused field.
    slots = z[:, 64:192].reshape((-1, 32, 4))
    return {
        "haste_change": z[:, 40] != 0,
        "cooldown": np.any(slots[:, :, 2] > 0, axis=1),
        "cast": np.any(slots[:, :, 0] > 0, axis=1),
        "channel": z[:, 6] > 0,
        "dot": np.any(z[:, 192:256] > 0, axis=1),
        "in_flight": np.any(slots[:, :, 3] > 0, axis=1),
        "pet": z[:, 12] > 0,
        "resource_cap": np.any(z[:, 21:34:6] > 0, axis=1),
        "overflow": np.any(z[:, 18:34:6] > 0, axis=1),
        "lust": z[:, 3] > 0,
        "buff": np.any(z[:, 44:64] != 0, axis=1),
        "history": history[:, -1, 7] > 0,
        "multi": z[:, 5] > 1,
    }


def summarize(panel, run, key, st, train, *, joint=None):
    schema = read(panel / "bases" / key / "schema.json")
    actions = schema["actions"]
    count = len(actions)
    check(1 < count <= 64, "mask width")
    expected = (legacy_dtype if joint is False else dtype)(len(schema["features"]))
    aim = Counter()
    retarget = np.array([name.startswith("target_") for name in actions], dtype=bool)
    totals = Counter()
    places, configs = [set() for _ in actions], set()
    eligible, teach, query, disagree, taken = np.zeros((5, count), np.int64)
    signals_total = Counter()
    for stem, sha in st["evidence"].items():
        path = run / "replay" / key / (stem + ".npz")
        check(digest(path) == sha, "training supervision changed")
        with np.load(path, allow_pickle=False) as z:
            for i, (tag, cid) in enumerate(z["keys"]):
                check(
                    cid in train and tag in ("dagger", "teacher"),
                    "unexpected supervision",
                )
                rows = z[f"block{i}"]
                check(rows.dtype == expected and len(rows) > 0, "training data format")
                if joint:
                    validate_targets(rows, tag == "teacher")
                    switch = retarget[rows["label"]]
                    directed = (rows["label_cast"] >= 0) & ~switch
                    secondary = directed & (rows["current"] >= 0) & (rows["label_cast"] != rows["current"])
                    masks = rows["target_mask"][np.arange(len(rows)), rows["label"]]
                    aim[str(tag) + "_explicit"] += int(switch.sum())
                    aim[str(tag) + "_directed"] += int(directed.sum())
                    aim[str(tag) + "_secondary"] += int(secondary.sum())
                    aim[str(tag) + "_choice"] += int(np.count_nonzero(masks & (masks - np.uint8(1))))
                    if tag == "dagger":
                        actual_switch = retarget[rows["a"]]
                        aim["policy_explicit"] += int(actual_switch.sum())
                        aim["correct_target_only"] += int(np.count_nonzero(
                            directed & (rows["label"] == rows["a"]) & (rows["label_cast"] != rows["cast"])))
                        aim["policy_secondary"] += int(np.count_nonzero(
                            (rows["cast"] >= 0) & (rows["current"] >= 0)
                            & (rows["cast"] != rows["current"]) & ~actual_switch))
                scores = rows["mask"]
                a, target = rows["a"], rows["label"]
                for arr in (a, target):
                    check(np.all((arr >= 0) & (arr < count)), "unmapped supervision")
                    check(
                        np.all((scores >> arr.astype(np.uint64)) & np.uint64(1)),
                        "illegal supervision",
                    )
                check(
                    (count == 64 or np.all(scores < (1 << count)))
                    and np.all((scores & (scores - np.uint64(1))) != 0),
                    "nondecision in supervision",
                )
                mask = (
                    (scores[:, None] >> np.arange(count, dtype=np.uint64))
                    & np.uint64(1)
                ) != 0
                eligible += mask.sum(axis=0)
                for j in np.nonzero(mask.any(axis=0))[0]:
                    places[j].add(str(cid))
                configs.add(str(cid))
                totals[str(tag)] += len(rows)
                if tag == "teacher":
                    check(np.array_equal(a, target), "expert did not demonstrate label")
                    teach += np.bincount(target, minlength=count)
                else:
                    query += np.bincount(target, minlength=count)
                    disagree += np.bincount(target[a != target], minlength=count)
                    taken += np.bincount(a, minlength=count)
                check(
                    all(np.isfinite(rows[col]).all() for col in ("x", "z", "hist")),
                    "missing observation",
                )
                for name, active in signals(rows["z"], rows["hist"]).items():
                    signals_total[name] += int(active.sum())
    check(
        totals["dagger"] == st["labels"] and set(signals_total) == set(SIGNALS),
        "replay total",
    )
    result = dict(
        rows=sum(totals.values()),
        teacher=totals["teacher"],
        dagger=totals["dagger"],
        changed=int(disagree.sum()),
        configs=len(configs),
        slots=count,
        legal=int((eligible > 0).sum()),
        labeled=int(((teach + query) > 0).sum()),
        missing=int(((eligible > 0) & (teach + query == 0)).sum()),
        signals=dict(signals_total),
        actions=[
            dict(
                slot=j,
                name=name,
                configs=len(places[j]),
                legal=int(eligible[j]),
                teacher=int(teach[j]),
                dagger=int(query[j]),
                disagree=int(disagree[j]),
                taken=int(taken[j]),
            )
            for j, name in enumerate(actions)
        ],
    )
    if joint:
        result["aim"] = dict(aim)
    return result


def inspect_memory(panel, run, protocol, state):
    specs = {}
    for k, ledger in state["specs"].items():
        allowed = {c["scene"]["cid"] for c in protocol["scenarios"]["train"][k]}
        specs[k] = summarize(panel, run, k, ledger, allowed, joint=third(protocol))
    keys = (
        "rows",
        "teacher",
        "dagger",
        "changed",
        "slots",
        "legal",
        "labeled",
        "missing",
    )
    total = {field: sum(row[field] for row in specs.values()) for field in keys}
    return dict(specs=specs, total=total)
