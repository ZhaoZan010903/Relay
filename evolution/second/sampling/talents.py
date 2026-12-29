"""Choice-node edits keep the selected path, costs and tiered nodes intact."""

import re

from engine_bridge.generic import choices
from evolution.arena.profiles import bits_for, check, encode, fixture_data, select_tree
from rotation_lab.scenarios import plain_fields

from .build_probe import ENGINE

DB, HEROES, ENABLED = fixture_data()
SPECS = {
    name.lower(): int(num)
    for name, num in re.findall(
        r"^  ([A-Z_]+)\s*= (\d+),",
        (ENGINE / "dbc/generated/sc_specialization_data.inc").read_text(),
        re.MULTILINE,
    )
    if int(num) > 1 and not name.startswith("PET_")
}
CLASSES = choices.CLASSES[1:]


def class_of(key):
    return next(c for c in CLASSES if key.startswith(c + "_"))


def entries(cls):
    return sorted((e for node in DB[cls].values() for e in node), key=lambda e: e["entry"])


def omnium(text):
    runes = entries("")
    by_name = {re.sub("[^a-z_]", "", r["name"].lower().replace(" ", "_")): r["entry"] for r in runes}
    out = {}
    for item in plain_fields(text).get("omnium_talents", "").split("/"):
        if item:
            token, _, rank = item.partition(":")
            out[int(token) if token.isdigit() else by_name[token]] = int(rank or 1)
    check(
        len(out) == len({e["node"] for e in runes if e["entry"] in out})
        and all(rank == 1 for rank in out.values()),
        "invalid omnium choice",
    )
    return out


def active(key, packet, hero):
    """SimC treats allocated traits under disabled hero selectors as rank zero."""
    nodes = DB[class_of(key)]
    info = choices.inspect(nodes, packet)
    check(
        info["spec_id"] == SPECS[key] and select_tree(nodes, packet) == hero,
        (key, "wrong spec or tree"),
    )
    ranks = {}
    for r in info["entries"]:
        if r["tree"] == 3:
            if r["hero"] != hero:
                continue
            check(r["entry"] in ENABLED, (key, "off-screen hero trait", r))
            # This build omits Aug from shared Chronowarden / Scalecommander trait
            # spec lists. SimC checks the selector; the two spenders are still exclusive.
            check(
                not (
                    r["entry"] == 122279
                    and SPECS[key] != 1473
                    or r["entry"] == 117536
                    and SPECS[key] != 1467
                ),
                (key, "wrong spender"),
            )
        else:
            check(not r["specs"] or SPECS[key] in r["specs"], (key, "wrong spec trait", r))
        check(1 <= r["rank"] <= r["max_rank"], "trait rank")
        ranks[r["entry"]] = r["rank"]
    return ranks


def clean(key, text, hero):
    nodes = DB[class_of(key)]
    head, parts = bits_for(nodes, text)
    for n, options in nodes.items():
        if options[0]["tree"] == 3 and (
            options[0]["hero"] != hero or key == "evoker_devastation" and n == 98931
        ):
            parts[n] = [0]
    return encode(head, parts)


def template(key, routes, h, variant):
    """Only take entire compatible subtrees from upstream same-specialization builds."""
    node_db = DB[class_of(key)]
    text = routes[h]["talents"]
    head, parts = bits_for(node_db, text)
    if key == "death_knight_frost":
        # MID2 spends only 10 class ranks and has no selected class choices.
        # Use the same DBC's MID1 complete class and hero subtrees for all QMC rows.
        name = "MID1_Death_Knight_Frost" + ("_Rider" if h else "") + ".simc"
        source = plain_fields((ENGINE.parent / "profiles/MID1" / name).read_text())["talents"]
        _, other = bits_for(node_db, source)
        for n in parts:
            if variant or node_db[n][0]["tree"] != 2:
                parts[n] = other[n]
    elif variant:
        _, other = bits_for(node_db, routes[1 - h]["talents"])
        for n in parts:
            if node_db[n][0]["tree"] in (1, 2):
                parts[n] = other[n]
    return clean(key, encode(head, parts), routes[h]["id"])


def switches(key, text, hero):
    info = choices.inspect(DB[class_of(key)], text)
    return [
        e
        for e in info["entries"]
        if e["alternatives"]
        and (
            e["tree"] != 3 or e["hero"] == hero and all(a["entry"] in ENABLED for a in e["alternatives"])
        )
    ]


def edit(text, edits):
    chars = [choices.BASE.index(c) for c in text]
    for e, alt in edits:
        for bit in range(2):
            i, j = divmod(e["choice_bit"] + bit, 6)
            chars[i] = (chars[i] & ~(1 << j)) | (((alt["choice_index"] >> bit) & 1) << j)
    return "".join(choices.BASE[i] for i in chars)


def samples(key, routes, h, points):
    hero = routes[h]["id"]
    anchor = routes[h]["talents"]
    if key == "evoker_devastation":
        anchor = clean(key, anchor, hero)
    switch = next(e for e in switches(key, anchor, hero) if e["tree"] == 3)
    pair = edit(anchor, [(switch, switch["alternatives"][0])])
    previous = set()
    result = []

    def add(t):
        signature = tuple(sorted(active(key, t, hero).items()))
        if signature not in previous:
            previous.add(signature)
            result.append(t)

    add(anchor)
    add(pair)
    choicesets = []
    for v in (False, True):
        text = template(key, routes, h, v)
        choicesets.append((text, switches(key, text, hero)))
    for point in points:
        text, opts = choicesets[int(point[0] >= 0.5)]
        edits = []
        for e, u in zip(opts, point[1:]):
            i = int(u * (1 + len(e["alternatives"])))
            if i:
                edits.append((e, e["alternatives"][i - 1]))
        add(edit(text, edits))
        if len(result) == 28:
            break
    check(len(result) == 28, (key, h, "insufficient distinct talent combinations", len(result)))
    return result


def diversity(key, ranks):
    tree = {e["entry"]: e["tree"] for e in entries(class_of(key))}
    return {
        group: len(
            {
                tuple(sorted((int(i), r) for i, r in row.items() if tree[int(i)] == index))
                for row in ranks
            }
        )
        for index, group in enumerate(["class", "spec", "hero"], 1)
    }


def continued_samples(key, routes, h, points, prior):
    """Keep the original two anchors. Reserve fresh Sobol proposals for both holdouts."""
    from .common import fingerprint

    hero = routes[h]["id"]
    core = samples(key, routes, h, points[:512])
    selected = core[:2]
    choicesets = []
    for v in (False, True):
        text = template(key, routes, h, v)
        choicesets.append((text, switches(key, text, hero)))
    # There are only 32 switch combinations per original Devastation
    # template. The other full class/spec path is from this same DBC revision.
    if key == "evoker_devastation":
        db = DB[class_of(key)]
        raw = (ENGINE.parent / "profiles/MID1/MID1_Evoker_Devastation_FS.simc").read_text()
        alternate = plain_fields(raw)["talents"]
        _, old = bits_for(db, alternate)
        for trees in ((1, 2), (1,), (2,)):
            head, now = bits_for(db, template(key, routes, h, False))
            for node in now:
                if db[node][0]["tree"] in trees:
                    now[node] = old[node]
            text = clean(key, encode(head, now), hero)
            choicesets.append((text, switches(key, text, hero)))
    seen = set(prior["seen_talents"])
    forbidden = set(prior["protected_talents"])

    def signature(code):
        return fingerprint({str(k): v for k, v in active(key, code, hero).items()})

    pending = set(map(signature, selected))
    check(not (pending & forbidden), "incompatible earlier anchor")
    new, repeat = [], []

    def consider(code):
        sig = signature(code)
        if sig in pending or sig in forbidden:
            return
        pending.add(sig)
        (repeat if sig in seen else new).append(code)

    for code in core[2:]:
        consider(code)
    for point in points:
        if len(new) >= 26:
            break
        text, opts = choicesets[int(point[0] * len(choicesets))]
        edits = []
        for e, u in zip(opts, point[1:]):
            index = int(u * (len(e["alternatives"]) + 1))
            if index:
                edits.append((e, e["alternatives"][index - 1]))
        consider(edit(text, edits))
    check(
        len(new) >= 10 and len(new) + len(repeat) >= 26,
        (key, h, "no disjoint legal choices for next round", len(new), len(repeat)),
    )
    # The final 4 and 6 are new dev and test signatures. Train on fresh
    # conditions whenever possible, filling any holes only from previous train.
    return selected + (new[10:] + repeat)[:16] + new[:10]


def extra_samples(key, routes, h, points, reserved, prior, amount):
    """Extra TRAIN builds only, completely separate from the reserved novel trees."""
    from .common import fingerprint

    hero = routes[h]["id"]
    def signature(code):
        return fingerprint({str(k): v for k, v in active(key, code, hero).items()})

    used = set(map(signature, reserved)) | set(prior["protected_talents"])
    source = []
    for variant in (False, True):
        code = template(key, routes, h, variant)
        source.append((code, switches(key, code, hero)))
    out = []
    for point in points:
        code, opts = source[int(point[0] >= 0.5)]
        edits = []
        for choice, u in zip(opts, point[1:]):
            i = int(u * (len(choice["alternatives"]) + 1))
            if i:
                edits.append((choice, choice["alternatives"][i - 1]))
        value = edit(code, edits)
        sig = signature(value)
        if sig not in used:
            out.append(value)
            used.add(sig)
        if len(out) == amount:
            break
    # Some classes have few independent active choice nodes. Use real
    # training builds with fresh items rather than invalid point edits.
    fallback = reserved[2:18]
    return out + [fallback[i % len(fallback)] for i in range(amount - len(out))]
