"""Deterministic static feature encoding. No per-split fit, scenario or score."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

from evolution.arena.profiles import DEFAULT_DIR, check, read
from rotation_lab.scenarios import GEAR_SLOTS

from .build_probe import ENGINE, REV, sha
from .common import SPLITS, fingerprint, write
from .gear import HOLD
from .probe import RATINGS, STATS
from .talents import CLASSES, HEROES, SPECS, class_of, entries

SCALES = dict(
    zip(STATS, (5000, 5000, 5000, 60000, 3000, 3000, 3000, 3000, 6000, 5000, 5000), strict=True)
)
TANKS = {
    "death_knight_blood",
    "demon_hunter_vengeance",
    "druid_guardian",
    "monk_brewmaster",
    "paladin_protection",
    "warrior_protection",
}
HEALERS = {
    "druid_restoration",
    "evoker_preservation",
    "monk_mistweaver",
    "paladin_holy",
    "priest_discipline",
    "priest_holy",
    "shaman_restoration",
}
EFFECT_GROUPS = ("trinket1", "trinket2", "main_hand", "off_hand", "jewelry", "armor")
WEAPON_TYPES = (
    "none",
    "dagger",
    "small",
    "beast",
    "sword",
    "mace",
    "axe",
    "fist",
    "warglaive",
    "1h",
    "beast_2h",
    "sword_2h",
    "mace_2h",
    "axe_2h",
    "staff",
    "polearm",
    "2h",
    "bow",
    "crossbow",
    "gun",
    "wand",
    "thrown",
    "beast_ranged",
    "ranged",
)


@lru_cache(None)
def mapping(cls):
    return entries(cls)


def effect_group(slot):
    if slot in EFFECT_GROUPS[:4]:
        return slot
    return "jewelry" if slot in ("neck", "finger1", "finger2") else "armor"


def encode(key, r):
    cls = class_of(key)
    names = []
    vector = []
    transforms = {}
    groups = {}

    def add(name, value, scale=1, offset=0):
        check(math.isfinite(value), name)
        names.append(name)
        vector.append(round(max(0.0, min(1.0, (value - offset) / scale)), 7))
        if scale != 1 or offset:
            transforms[name] = [offset, scale]

    def close(group):
        groups[group] = [max((g[1] for g in groups.values()), default=0), len(names)]

    for c in CLASSES:
        add("class." + c, c == cls)
    for k in sorted(SPECS):
        add("spec." + k, k == key)
    for hero in sorted(HEROES):
        add(f"hero.{hero}", hero == r["hero_id"])
    close("identity")
    for i in range(max(len(mapping(c)) for c in CLASSES)):
        es = mapping(cls)
        fraction = 0
        if i < len(es):
            entry = es[i]
            ranks = r["ranks"]
            rank = ranks.get(entry["entry"], ranks.get(str(entry["entry"]), 0))
            fraction = rank / max(1, entry["max_rank"])
        add(f"rank.{i}", fraction)
    # max_rank is class-dependent, so it is specified in the per-class table only.
    for e in mapping(""):
        add(f"omnium.{e['entry']}", r["omnium"].get(e["entry"], r["omnium"].get(str(e["entry"]), 0)))
    close("talents")
    for section in ("gear", "initial"):
        for stat, scale in SCALES.items():
            add(f"{section}.{stat}", r[section][stat], scale)
    budget = sum(r["gear"][stat] for stat in RATINGS)
    add("gear.secondary_budget", budget, 5000)
    for stat in RATINGS:
        add("share." + stat, r["gear"][stat] / max(1, budget))
    close("stats")
    add("ilvl.mean", r["ilvl"], 160, 200)
    for slot in GEAR_SLOTS:
        item = r["items"].get(slot, {})
        add("ilvl." + slot, item.get("ilevel", 0), 160, 200)
        add("set_item." + slot, bool(item.get("set_id")))
    for hand, weapon in zip(("main_hand", "off_hand"), r["weapons"], strict=True):
        for i, name in enumerate(WEAPON_TYPES):
            add(f"{hand}.type.{name}", i == weapon["type"])
        add(hand + ".dps", weapon["dps"], 500)
        add(hand + ".speed", weapon["speed"], 5)
    for tier in ("MID1", "MID2"):
        for n in (2, 4):
            add(f"{tier}.{n}pc", any(s["tier"] == tier and s["pieces"] == n for s in r["sets"]))
    add("other_set_bonuses", sum(s["tier"] not in ("MID1", "MID2") for s in r["sets"]), 4)
    close("gear")
    for group in EFFECT_GROUPS:
        fx = [e for e in r["effects"] if effect_group(e["slot"]) == group]
        prefix = "fx." + group + "."
        add(prefix + "count", len(fx), 12)
        for i, label in enumerate(("equip", "use", "passive")):
            add(prefix + label, any(e["type"] == i for e in fx))
        for field in ("custom", "stat_buff", "execute", "buff"):
            add(prefix + field, any(e[field] for e in fx))
        for field, scale in (("cooldown", 240), ("duration", 120), ("rppm", 20), ("max_stacks", 40)):
            add(prefix + field, max((e[field] for e in fx), default=0), scale)
        add(prefix + "chance", max((e["chance"] for e in fx if 0 < e["chance"] <= 1), default=0))
        add(prefix + "enchant", any(e["source"] in (1, 9) for e in fx))
        add(prefix + "gem", any(e["source"] == 3 for e in fx))
    close("mechanics")
    return vector, {"features": names, "width": len(names), "groups": groups, "linear": transforms}


def roster(results):
    cfg = read(DEFAULT_DIR / "roster.json")["specs"]
    check(len(SPECS) == 40 and set(results) == set(SPECS) - TANKS - HEALERS, "roster")
    rows = {}
    for key, sid in sorted(SPECS.items()):
        role = "tank" if key in TANKS else "healer" if key in HEALERS else "dps"
        row = {"role": role, "spec_id": sid, "player_class": class_of(key), "supported": key in results}
        if key in results:
            meta = cfg[key]
            row.update(
                metric=meta["metric"],
                group=meta["group"],
                status="experimental" if meta["group"] in ("extra", "team") else "MID2",
                heroes=[{"id": h["id"], "name": h["name"]} for h in meta["heroes"]],
                players=5 if meta["group"] == "team" else 1,
                allies=results[key]["allies"],
                g0_sha256=results[key]["g0_sha256"],
            )
        else:
            row.update(metric=None, status="unsupported")
        rows[key] = row
    return {
        "specs": rows,
        "role_counts": Counter(s["role"] for s in rows.values()),
        "limitations": "未建立坦克生存、减伤或治疗量、过量治疗指标。增辉固定五人，以团队总 DPS 计分。",
    }


def publish(path, results, minimum, seed, binary):
    write(path / "roster.json", roster(results))
    schema = None
    summary = {}
    previous = set()
    for split in SPLITS:
        specs = {}
        items = set()
        for key in results:
            rows = results[key]["rows"][split]
            check(len(rows) == {"train": 48 + results[key]["bonus"], "dev": 12, "test": 24}[split], "count")
            for row in rows:
                vec, contract = encode(key, row)
                if schema is None:
                    schema = contract
                check(
                    schema == contract and len(set(schema["features"])) == schema["width"],
                    "static layout",
                )
                row["static"] = vec
                ids = {it["id"] for it in row["items"].values()}
                if row["kind"] in ("joint", "gear"):
                    neck, trinkets = HOLD[split]
                    check((ids - previous) & {neck, *trinkets.values()}, "no unseen DBC item")
                items.update(ids)
            previous_vectors = [
                fingerprint(r["static"])
                for group in results[key]["rows"].values()
                for r in group
                if "static" in r
            ]
            check(
                len(previous_vectors) == len(set(previous_vectors)), (key, "duplicate static vectors")
            )
            specs[key] = rows
        fresh = len(items - previous)
        previous.update(items)
        data = [r for rows in specs.values() for r in rows]
        summary[split] = {
            "profiles": len(data),
            "kinds": Counter(r["kind"] for r in data),
            "new_items": fresh,
            "ilvl_320_340": sum(320 <= r["ilvl"] <= 340 for r in data),
            "ilvl_range": [min(r["ilvl"] for r in data), max(r["ilvl"] for r in data)],
            "warnings": Counter(w for r in data for w in r["warnings"]),
        }
        write(
            path / split / "manifest.json",
            {"specs": specs, "width": schema["width"], "minimum": minimum, "split": split},
        )
    schema.update(
        version=1,
        game="12.1.7.71586",
        source=REV,
        entries={c: mapping(c) for c in CLASSES},
        omnium=mapping(""),
        heroes=HEROES,
        rank_normalization="rank.i = active rank / entries[player_class][i].max_rank, zero if absent",
        normalization="clip((x-offset)/scale,0,1); linear[name]=[offset,scale], default [0,1]",
        input="SimC static fields only, with no scenario, file ID, split, run seed or combat result",
    )
    write(path / "schema.json", schema)
    write(
        path / "audit.json",
        {
            "probe_sha256": binary,
            "seed": seed,
            "minimum": minimum,
            "width": schema["width"],
            "splits": summary,
            "manifests": {s: sha(path / s / "manifest.json") for s in SPLITS},
            "dbc": {
                name: sha(ENGINE / "dbc/generated" / (name + ".inc"))
                for name in (
                    "trait_data",
                    "item_data",
                    "item_set_bonus",
                    "item_effect",
                    "item_bonus",
                    "sc_specialization_data",
                )
            },
            "train_distinct_trees": {key: data["choices"] for key, data in results.items()},
            "extra_characters": {k: d["bonus"] for k, d in results.items()},
        },
    )
    print("Published", path, "width", schema["width"])
