"""Descriptive support checks for held-out talents, effects and stat ranges.

All distances are to training configurations of the same specialization.
They use only input fields and never rank or select a policy.
"""

from __future__ import annotations

from collections import Counter
import numpy as np
from ..design import check, identity
from ..scores import aggregate

RATINGS = {
    "crit_rating": "暴击",
    "haste_rating": "急速",
    "mastery_rating": "精通",
    "versatility_rating": "全能",
}
BANDS = {
    "outside_low": "低于训练范围",
    "lower": "低区间",
    "central": "中区间",
    "upper": "高区间",
    "outside_high": "高于训练范围",
}


def boundaries(xs):
    return list(map(float, np.quantile(xs, [0, 0.25, 0.75, 1])))


def band(x, v):
    lo, a, b, hi = v
    if x < lo:
        return "outside_low"
    if x > hi:
        return "outside_high"
    return "lower" if x < a else "upper" if x > b else "central"


def difference(left, right):
    return sum(abs(left.get(k, 0) - right.get(k, 0)) for k in left.keys() | right.keys())


def item_ids(row):
    return {s: v["id"] for s, v in row["items"].items() if v["id"]}


def episodes(train, test, cases):
    ranges = {f: boundaries([r["initial"][f] for r in train]) for f in RATINGS}
    known = {field: {r[field] for r in train} for field in ("gear_sha256", "talent_sha256")}
    vectors = {np.asarray(r["static"], "<f4").tobytes() for r in train}
    items = [item_ids(r) for r in train]
    effects = {int(v["spell"]) for r in train for v in r["effects"] if v["spell"]}
    slots = {
        s: {v[s] for v in items if s in v} for s in ("main_hand", "off_hand", "trinket1", "trinket2")
    }
    known_trinkets = slots["trinket1"] | slots["trinket2"]
    known_weapons = slots["main_hand"] | slots["off_hand"]
    builds = {identity(r["sets"]) for r in train}
    for c in cases:
        r = test[c["cid"]]
        check(
            r["gear_sha256"] == c["gear_digest"] and r["talent_sha256"] == c["talent_digest"],
            "feature metadata",
        )
        ranks = r["ranks"]
        kit = item_ids(r)
        d = dict(
            new_gear=r["gear_sha256"] not in known["gear_sha256"],
            new_talent=r["talent_sha256"] not in known["talent_sha256"],
            new_vector=np.asarray(r["static"], "<f4").tobytes() not in vectors,
            min_talent_nodes=min(difference(ranks, prior["ranks"]) for prior in train),
            min_slots=min(
                sum(kit.get(k) != previous.get(k) for k in kit.keys() | previous.keys())
                for previous in items
            ),
            unseen_effects=sorted({int(v["spell"]) for v in r["effects"] if v["spell"]} - effects),
            unseen_sets=identity(r["sets"]) not in builds,
            unseen_trinket=any(
                kit[q] not in known_trinkets for q in ("trinket1", "trinket2") if q in kit
            ),
            unseen_weapon=any(
                kit[q] not in known_weapons for q in ("main_hand", "off_hand") if q in kit
            ),
            ratings={field: r["initial"][field] for field in RATINGS},
            bands={field: band(r["initial"][field], limits) for field, limits in ranges.items()},
        )
        check((d["min_talent_nodes"] == 0) == (not d["new_talent"]), "talent identity mismatch")
        d["outside"] = sum(q.startswith("outside") for q in d["bands"].values())
        c["domain"] = d
    return dict(
        ranges=ranges,
        vectors=len(vectors),
        configs=len(train),
        weapon_ids=len(known_weapons),
        trinket_ids=len(known_trinkets),
        effect_spells=len(effects),
        new_talents=sum(c["domain"]["new_talent"] for c in cases),
        new_equipment=sum(c["domain"]["new_gear"] for c in cases),
        new_vectors=sum(c["domain"]["new_vector"] for c in cases),
        out_of_range=sum(bool(c["domain"]["outside"]) for c in cases),
    )


def groups(cells):
    def stats(b):
        if not b:
            return None
        r = aggregate(b)
        r["v1"] = float(np.mean([c["gains"]["v1"] for c in b]))
        r["specs"] = len({c["scene"]["spec"] for c in b})
        r["kinds"] = dict(Counter(c["kind"] for c in b))
        return r

    dimensions = [
        ("副属性均在训练范围", lambda d: not d["outside"]),
        ("至少一项副属性超范围", lambda d: d["outside"]),
        ("至少一件未见武器", lambda d: d["unseen_weapon"]),
        ("至少一件未见饰品", lambda d: d["unseen_trinket"]),
        ("未见套装效果组合", lambda d: d["unseen_sets"]),
        ("至少一个未见物品特效", lambda d: d["unseen_effects"]),
        ("激活节点等级与训练不同", lambda d: d["new_talent"]),
        ("装备签名新且物品组合相同", lambda d: d["new_gear"] and not d["min_slots"]),
        ("至少一个物品栏更换物品", lambda d: d["min_slots"]),
    ]
    segment = {label: stats([c for c in cells if f(c["domain"])]) for label, f in dimensions}
    for f, key in RATINGS.items():
        for bin_name, bin_label in BANDS.items():
            segment[key + " · " + bin_label] = stats(
                [c for c in cells if c["domain"]["bands"][f] == bin_name]
            )
    return {k: v for k, v in segment.items() if v is not None}
