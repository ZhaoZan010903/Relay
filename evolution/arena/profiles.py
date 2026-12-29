"""Prepare only G0, experimental high equipment and new, disjoint evaluation fixtures.

Uses public G0 inputs. Prior G4/G5 items and outcome files are never loaded.
Run at the workspace root. The portable runner does not need these sources.
"""

from __future__ import annotations
import argparse, json, math, re, shutil, struct, zlib
from pathlib import Path
import numpy as np
from engine_bridge.generic import choices
from rotation_lab.scenarios import GEAR_SLOTS, plain_fields
from .build import ROOT, SOURCE, FROZEN, sha

DEFAULT_DIR = ROOT / "out/arena/panel"
HISTORY = {
    "death_knight_frost": "dkcycle01",
    "death_knight_unholy": "uhwide01",
    "demon_hunter_devourer": "stage14",
    "demon_hunter_havoc": "test13",
    "druid_feral": "stage14",
    "hunter_beast_mastery": "window48",
    "hunter_marksmanship": "mmwide03",
    "hunter_survival": "test02",
    "mage_arcane": "test04",
    "mage_fire": "stage14",
    "mage_frost": "test04",
    "monk_windwalker": "test13",
    "paladin_retribution": "ret2v3",
    "priest_shadow": "test13",
    "rogue_assassination": "test13",
    "rogue_outlaw": "test06",
    "rogue_subtlety": "cycle02plus",
    "shaman_elemental": "test11",
    "shaman_enhancement": "test02",
    "warlock_affliction": "test05",
    "warlock_demonology": "test05",
    "warlock_destruction": "test11",
    "warrior_arms": "test02",
    "warrior_fury": "test11",
}
EXTRAS = ["druid_balance", "evoker_devastation", "evoker_augmentation"]
ALL = sorted([*HISTORY, *EXTRAS])
STATS = ("crit_rating", "haste_rating", "mastery_rating", "versatility_rating")


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def bits_for(nodes, talent):
    bits = [(choices.BASE.index(c) >> j) & 1 for c in talent for j in range(6)]
    pos = 152
    result = {}
    for n in sorted(nodes):
        begin = pos
        pos += 1
        if bits[begin]:
            pos += 1
            if bits[begin + 1]:
                pos += 1
                if bits[pos - 1]:
                    pos += 6
                pos += 1
                if bits[pos - 1]:
                    pos += 2
        result[n] = bits[begin:pos]
    check(pos <= len(bits) and len(bits) - pos < 12 and not any(bits[pos:]), "trait packet length")
    return bits[:152], result


def encode(head, parts):
    bits = head + [b for n in sorted(parts) for b in parts[n]]
    bits += [0] * (-len(bits) % 6)
    return "".join(choices.BASE[sum(bits[k + j] << j for j in range(6))] for k in range(0, len(bits), 6))


def select_tree(nodes, t):
    raw = choices.inspect(nodes, t)
    selected = [r["hero"] for r in raw["entries"] if r["tree"] == 4]
    check(len(selected) <= 1, "multiple hero trees enabled")
    return selected[0] if selected else None


def new_tree(nodes, t, tree, enabled):
    head, parts = bits_for(nodes, t)
    check(encode(head, parts).rstrip("A") == t.rstrip("A"), "talent bit roundtrip")
    spec = choices.inspect(nodes, t)["spec_id"]
    used = 0
    for node, items in nodes.items():
        if items[0]["tree"] not in (3, 4):
            continue
        # As in SimC trait_data_t::is_hero_trait_available, the selector authorizes
        # shared nodes for Augmentation even if the DBC entry only lists the other spec.
        # Use Mass Eruption for Augmentation, never the Devastation-specific spender.
        opts = [
            a
            for a in items
            if tree == a["hero"]
            and (
                not a["specs"]
                or spec in a["specs"]
                or (spec == 1473 and a["tree"] == 3 and a["name"] != "Mass Disintegrate")
            )
            and (a["tree"] == 4 or a["entry"] in enabled)
        ]
        if not opts:
            parts[node] = [0]
            continue
        pick = opts[0]
        used += int(pick["tree"] == 3)
        # Exactly one option per choice node, including the hero selector.
        rank = [1, 1, 0]
        i = pick["choice_index"]
        parts[node] = rank + ([1, i & 1, (i >> 1) & 1] if len(items) > 1 else [0])
    out = encode(head, parts)
    check(select_tree(nodes, out) == tree and 11 <= used <= 16, ("hero vertex count", tree, used))
    return out


def fixture_data():
    raw = (SOURCE / "engine/dbc/generated/trait_data.inc").read_text()
    names = {
        int(k): v
        for k, v in re.findall(r'\{\s*(\d+), "([^"]+)", \d+ \}', raw.split("__trait_sub_tree_data")[1])
    }
    valid = set()
    for line in raw.splitlines()[2:]:
        if not line.startswith("  {"):
            break
        row = json.loads(line.strip().rstrip(",").replace("{", "[").replace("}", "]"))
        if row[0] == 3 and row[10] > 0 and row[11] > 0 and row[4] > 0:
            valid.add(row[2])
    return choices.table(SOURCE), names, valid


def heroes(fixtures, key, m):
    db, names, enabled = fixtures
    nodes = db[next(c for c in db if key.startswith(c + "_"))]
    base = m["talents"][0]
    sid = choices.inspect(nodes, base)["spec_id"]
    options = [i["hero"] for tt in nodes.values() for i in tt if i["tree"] == 4 and sid in i["specs"]]
    chosen = select_tree(nodes, base)
    check(len(options) == len(set(options)) == 2, (key, options))
    if chosen:
        options.sort(key=lambda h: h != chosen)
    rows = []
    for h in options:
        match = next((i for i, v in enumerate(m["talents"]) if select_tree(nodes, v) == h), None)
        text = m["talents"][match] if match is not None else new_tree(nodes, base, h, enabled)
        rows.append(
            dict(
                id=h,
                name=names[h],
                talents=text,
                source=f"profile_T{match}" if match is not None else "dbc_choice",
            )
        )
    return rows


def source_for(key):
    base = (
        "roster-study31"
        if key in EXTRAS
        else "roster-g4.3"
        if key == "rogue_subtlety"
        else "roster-balanced-g4.3a"
    )
    return FROZEN / base / key


def gear_level(raw):
    return float(re.search(r"^# gear_ilvl=([0-9.]+)$", raw, re.M)[1])


def updated(text, changes):
    text = "\n".join(x for x in text.splitlines() if not x.startswith(("# gear_", "# Gear Summary")))
    for k, v in changes.items():
        text, n = re.subn("^" + k + "=.*$", lambda m: k + "=" + v, text, flags=re.M)
        check(n == 1, "missing or duplicate field " + k)
    return text.rstrip() + "\n"


def rescale(text, level, ring=None):
    items = plain_fields(text)
    changes = {}
    for slot in GEAR_SLOTS:
        if slot not in items:
            continue
        value = ring if slot == "finger2" and ring else items[slot]
        changes[slot] = re.sub(",ilevel=([0-9.]+)", "", value) + f",ilevel={level}"
    return updated(text, changes)


def rings():
    # Prefer non-crafted pieces with one ordinary gem. Only MID2 G0 sources.
    entries = {}
    for key in sorted(HISTORY):
        x = plain_fields((source_for(key) / "G0.simc").read_text())
        for slot in ("finger1", "finger2"):
            v = x[slot]
            if "crafted" in v or ("gem_id=" in v and not re.search("gem_id=240(898|906|916)(,|$)", v)):
                continue
            entries.setdefault(v.split(",")[0], v)
    return entries


def convert(key, schema, dst):
    tag = HISTORY[key]
    folder = FROZEN / (
        "dev/" + tag if key == "rogue_subtlety" else "m9-dev/" + tag + "-" + key.replace("_", "-")
    )
    path = folder / "actor.rly"
    plan = read(folder / "plan.json")
    check(
        plan["purpose"] == "dev" and (folder / "audit.json").exists() and plan["actor"] == sha(path),
        "unchecked starting weights " + key,
    )
    # Import by field name. Added columns get zero coefficients. No action remapping.
    data = path.read_bytes()
    n, a, b, o, num, mode = struct.unpack_from("<6I", data, 8)
    check(
        data[:8] == b"RLYACT01"
        and zlib.crc32(data[8:-4]) == int.from_bytes(data[-4:], "little")
        and mode == 0,
        "invalid starting file",
    )
    if num == schema["schema_id"]:
        shutil.copyfile(path, dst)
        conversion = "identity"
    else:
        old = read(FROZEN / "roster-balanced-g4" / key / "schema.json")
        check(
            num == old["schema_id"]
            and old["actions"] == schema["actions"]
            and len(old["features"]) == n
            and set(old["features"]) <= set(schema["features"]),
            "unsupported migration " + key,
        )
        pos = [schema["features"].index(f) for f in old["features"]]
        width = len(schema["features"])
        raw = np.frombuffer(data[32:-4], "<f4")
        mu = np.zeros(width, "<f4")
        inv = np.ones_like(mu)
        first = np.zeros((width, a), "<f4")
        mu[pos] = raw[:n]
        inv[pos] = raw[n : 2 * n]
        first[pos] = raw[2 * n + a : 2 * n + a + n * a].reshape(n, a)
        payload = (
            struct.pack("<6I", width, a, b, o, schema["schema_id"], 0)
            + mu.tobytes()
            + inv.tobytes()
            + raw[2 * n : 2 * n + a].tobytes()
            + first.tobytes()
            + raw[2 * n + a + n * a :].tobytes()
        )
        dst.write_bytes(b"RLYACT01" + payload + struct.pack("<I", zlib.crc32(payload)))
        conversion = "zero_new_features"
    return dict(label=folder.name, original_sha=sha(path), sha256=sha(dst), conversion=conversion)


def prepare(out, minimum=330):
    check(
        math.isfinite(minimum) and 200 <= minimum <= 350, "minimum item level outside supported game version"
    )
    out.mkdir(parents=True, exist_ok=True)
    fixtures = fixture_data()
    other = rings()
    registry = {}
    for key in ALL:
        folder = out / key
        folder.mkdir(exist_ok=True)
        src = source_for(key)
        m = read(src / "spec.json")
        orig = (src / "G0.simc").read_text()
        check(sha(src / "G0.simc") == m["gear"]["0"]["sha256"], "G0 changed")
        group = (
            "sub"
            if key == "rogue_subtlety"
            else "team"
            if key == "evoker_augmentation"
            else "extra"
            if key in EXTRAS
            else "core"
        )
        schema = read(ROOT / "engine_bridge/schema.json" if group == "sub" else src / "schema.json")
        save(folder / "schema.json", schema)
        for ally in schema.get("roster", [])[1:]:
            check(sha(src / ally["profile"]) == ally["sha256"], "team member changed")
            shutil.copyfile(src / ally["profile"], folder / ally["profile"])
        builds = heroes(fixtures, key, m)
        native = gear_level(orig)
        base = orig if native >= minimum else rescale(orig, max(math.ceil(minimum) + 6, 338))
        items = plain_fields(base)
        swap = [
            v for k, v in other.items() if k not in [items[s].split(",")[0] for s in ("finger1", "finger2")]
        ]
        check(len(swap) >= 2, "two different rings required")
        gear = {
            "base": base,
            "swap": rescale(base, max(math.ceil(minimum) + 2, 332), swap[0]),
            "unseen": rescale(base, max(math.ceil(minimum) + 4, 335), swap[1]),
            "low": orig if native < minimum else rescale(orig, min(320, math.floor(minimum) - 5)),
        }
        initial = (
            convert(key, schema, folder / "initial.rly") if key in HISTORY and native >= minimum else None
        )
        if initial is None:
            (folder / "initial.rly").unlink(missing_ok=True)
        for ix, build in enumerate(builds):
            for name, text in gear.items():
                profile = updated(text, {"talents": build["talents"]})
                (folder / f"H{ix}-{name}.simc").write_text(profile)
        if (
            select_tree(
                fixtures[0][next(c for c in fixtures[0] if key.startswith(c + "_"))], m["talents"][0]
            )
            is None
            and native < minimum
        ):
            (folder / "H2-low.simc").write_text(orig)
        registry[key] = dict(
            initial=initial,
            group=group,
            base_level=native,
            metric=m["metric"],
            heroes=builds,
            schema_id=schema["schema_id"],
            source=sha(src / "G0.simc"),
            native_training=native >= minimum,
            ring_change=[v.split(",")[0] for v in swap[:2]],
        )
    save(out / "roster.json", dict(minimum=minimum, specs=registry))
    print(
        "PREPARED",
        len(registry),
        "hero routes",
        2 * len(registry),
        "dbc",
        sum(h["source"] == "dbc_choice" for r in registry.values() for h in r["heroes"]),
        "cold",
        sum(not x["initial"] for x in registry.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT_DIR)
    p.add_argument("--minimum-ilvl", type=float, default=330)
    a = p.parse_args()
    prepare(a.out, a.minimum_ilvl)
