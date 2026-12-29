"""Slot-valid swaps using this build's DBC, plus explicit synthetic controls."""

from __future__ import annotations

import re
from functools import lru_cache

from evolution.arena.profiles import check, updated
from rotation_lab.scenarios import GEAR_SLOTS, plain_fields

from .build_probe import ENGINE
from .probe import ATTRS, RATINGS
from .talents import class_of

# Columns are cloth, leather, mail and plate. Rows are non-tier armor from
# this build with no class restrictions. Inventory 20 also fits chest.
ARMOR = {
    "head": (268242, 268219, 268230, 268229),
    "shoulders": (268241, 268246, 268231, 268226),
    "chest": (268221, 268235, 268223, 268222),
    "hands": (268243, 268234, 268238, 268220),
    "legs": (268236, 268225, 268237, 268224),
}
TYPES = (
    ("mage", "priest", "warlock"),
    ("demon_hunter", "druid", "monk", "rogue"),
    ("evoker", "hunter", "shaman"),
    ("death_knight", "paladin", "warrior"),
)
SLOTS = {
    "head": (1,),
    "shoulders": (3,),
    "chest": (5, 20),
    "hands": (10,),
    "legs": (7,),
    "finger2": (11,),
    "trinket1": (12,),
    "trinket2": (12,),
    "neck": (2,),
}
# Restrict strength/agility/intellect-specific trinkets to matching roles.
TRINKETS = {
    "strength": (270175, 270173, 270168, 270167),
    "agility": (270175, 270173, 270168, 270167, 281215, 270164, 273796),
    "intellect": (270168, 270167, 250215, 281215, 270164, 273796, 273649),
}
RINGS = (268249, 268252, 268266, 281029)
HOLD = {
    "dev": (268250, {"strength": 270169, "agility": 270169, "intellect": 270174}),
    "test": (268251, {"strength": 270163, "agility": 270166, "intellect": 270161}),
}
LEVELS = (301, 304, 308, 311, 314, 318, 321, 324, 327, 331, 334, 337, 340, 344)


def pick(values, u):
    return values[int(len(values) * u)]


@lru_cache
def catalog():
    ids = set(RINGS)
    for vals in [*ARMOR.values(), *TRINKETS.values()]:
        ids.update(vals)
    for neck, trinkets in HOLD.values():
        ids.update([neck, *trinkets.values()])
    source = (ENGINE / "dbc/generated/item_data.inc").read_text()
    items = {}
    for match in re.finditer(
        r'^  \{ "([^"]+)", (' + "|".join(map(str, sorted(ids))) + r"), (.*)$", source, re.MULTILINE
    ):
        name, item, tail = match.groups()
        fields = tail.split(", ")
        check(int(fields[4]) <= 90 and int(fields[9]) == 4 and fields[17] == "0xffff", (name, fields))
        token = re.sub("[^a-z0-9_]", "", name.lower().replace(" ", "_"))
        items[int(item)] = (token, int(fields[8]), int(fields[10]))
    check(set(items) == ids, "missing local DBC items")
    return items


def id_of(value):
    return int(re.search(r",id=(\d+)", value)[1])


def scaled(value, level):
    return re.sub(r",ilevel=[0-9.]+", "", value) + f",ilevel={level}"


def replacement(key, slot, item, level):
    name, inventory, sub = catalog()[item]
    check(
        inventory in SLOTS[slot] and (slot not in ARMOR or class_of(key) in TYPES[sub - 1]),
        (key, slot, item),
    )
    return f"{name},id={item},ilevel={level}"


def primary(receipt):
    return max(ATTRS, key=receipt["gear"].get)


def tier_slots(receipt):
    tier = {s["id"] for s in receipt["sets"] if s["tier"] in ("MID1", "MID2")}
    return [s for s in ARMOR if receipt["items"][s]["set_id"] in tier]


def remove_tier(key, changes, receipt, keep, offset):
    slots = tier_slots(receipt)
    check(len(slots) in (4, 5), (key, "expected native four-piece", slots))
    column = next(i for i, c in enumerate(TYPES) if class_of(key) in c)
    for slot in (slots[offset:] + slots[:offset])[: len(slots) - keep]:
        level = receipt["items"][slot]["ilevel"]
        if slot in changes:
            level = int(changes[slot].split(",ilevel=")[-1])
        changes[slot] = replacement(key, slot, ARMOR[slot][column], level)


def render(base, talent, changes=None, overrides=None):
    # Keep actions including comments, order, names and conditions untouched.
    text = updated(base, {"talents": talent, **(changes or {})})
    text = (
        "\n".join(line for line in text.splitlines() if not line.startswith("# set_bonus=")).rstrip()
        + "\n"
    )
    for stat, points in (overrides or {}).items():
        text += f"gear_{stat}={points}\n"
    return text + "override.bloodlust=0\n"


def paired(key, h, anchor, talents, receipt, i):
    main = primary(receipt)
    points = receipt["gear"]
    changes = {}
    overrides = {}
    talent = talents[0]
    if i < 3:
        stat = RATINGS[i + 1]
        shift = min(120, int(points["crit_rating"] // 2))
        overrides = {"crit_rating": int(points["crit_rating"]) - shift, stat: int(points[stat]) + shift}
        variable = "crit_to_" + stat.removesuffix("_rating")
    elif i == 3:
        overrides = {main: round(points[main] * (1.05 if h == 0 else 0.95))}
        variable = "primary_budget"
    elif i == 4:
        talent = talents[1]
        variable = "hero_choice"
    elif i == 5:
        slot = "trinket" + str(h + 1)
        existing = {v["id"] for v in receipt["items"].values()}
        choices = [t for t in TRINKETS[main] if t not in existing]
        changes[slot] = replacement(key, slot, choices[h], receipt["items"][slot]["ilevel"])
        variable = slot
    else:
        remove_tier(key, changes, receipt, len(tier_slots(receipt)) - 1, h)
        variable = "tier_slot"
    return render(anchor, talent, changes, overrides), variable, overrides


def sampled(key, split, i, base, talent, receipt, u, minimum):
    main = primary(receipt)
    fields = plain_fields(base)
    # 80% of continuous proposals focus on 320–340. Levels vary across slots.
    levels = sorted(set([l for l in LEVELS if l >= minimum] + [minimum]))
    peak = [l for l in levels if 320 <= l <= 340]
    pool = peak if peak and u[0] < 0.8 else levels
    level = pick(pool, u[1])
    center = levels.index(level)
    changes = {}
    for s, v in zip(GEAR_SLOTS, u[8:24], strict=True):
        if s in fields:
            pos = max(0, min(len(levels) - 1, center + int(3 * v) - 1))
            changes[s] = scaled(fields[s], levels[pos])
    remove_tier(key, changes, receipt, pick((0, 2, 2, 4, 4), u[2]), int(4 * u[3]))

    def swap(slot, item):
        lvl = int(changes[slot].split(",ilevel=")[-1])
        changes[slot] = replacement(key, slot, item, lvl)

    pool = TRINKETS[main]
    first = pick(pool, u[4])
    swap("trinket1", first)
    swap("trinket2", pick([t for t in pool if t != first], u[5]))
    if u[6] < 0.8:
        swap("finger2", pick([i for i in RINGS if i != id_of(fields["finger1"])], u[7]))
    if split in HOLD:
        neck, trinkets = HOLD[split]
        if i % 3 != 0:
            swap("neck", neck)
        if i % 3 != 1:
            swap("trinket1" if i % 2 else "trinket2", trinkets[main])
    return render(base, talent, changes)


def redistribute(receipt, u):
    # Positive shares of a fixed, *measured* item budget. No pool or score fitting.
    stats = receipt["gear"]
    raw = [stats[s] for s in RATINGS]
    total = round(sum(raw))
    weights = [0.10 + v**2 for v in u[:4]]
    portions = [round(0.45 * x + 0.55 * total * w / sum(weights)) for x, w in zip(raw, weights)]
    portions[portions.index(max(portions))] += total - sum(portions)
    check(min(portions) > 0 and sum(portions) == total, "secondary budget drift")
    main = primary(receipt)
    return {**dict(zip(RATINGS, portions)), main: round(stats[main] * (0.94 + 0.12 * u[4]))}


def low(base, talent, minimum, i, round_index=0):
    level = min((278, 288, 298)[i // 2], minimum - 1 - (2 - i // 2) * 5)
    if round_index:
        # Keep three distinct levels per round, rotating away from all
        # previously measured extrapolation loadouts.
        old = [min(x, minimum - 1 - (2 - j) * 5) for j, x in enumerate((278, 288, 298))]
        fresh = [v for offset in range(100) for v in (max(old) - offset,) if v not in old and v >= 200]
        idx = (round_index - 1) * 3 + 2 - i // 2
        if idx >= len(fresh):
            raise ValueError("no remaining low-level controls")
        level = fresh[idx]
    slots = plain_fields(base)
    return render(base, talent, {s: scaled(slots[s], level) for s in GEAR_SLOTS if s in slots})
