"""Reproducible sampling and a static, outcome-free validation pass."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from scipy.stats import qmc

from evolution.arena.profiles import DEFAULT_DIR, check, read, rescale, source_for
from rotation_lab.scenarios import GEAR_SLOTS, plain_fields

from . import gear
from .build_probe import WORK, sha
from .common import SPLITS, fingerprint, write
from .probe import RATINGS, probe
from .talents import SPECS, active, diversity, omnium, samples, continued_samples, extra_samples
from ..design import extra_characters

SEED = 7390581


def actions(text):
    return [x for x in text.splitlines() if x.startswith("actions")]


def checks(key, hero, text, data, minimum, kind):
    fields = plain_fields(text)
    check(
        data["players"] == (5 if key == "evoker_augmentation" else 1)
        and data["level"] == 90
        and data["sid"] == SPECS[key]
        and data["heroes"] == [hero],
        (key, "actor"),
    )
    check(
        data["talents"] == fields["talents"] and active(key, data["talents"], hero) == data["ranks"],
        (key, "active ranks or selector changed", data["talents"]),
    )
    slots = data["items"]
    check(len(slots) in (15, 16) and set(slots) == set(fields) & set(GEAR_SLOTS), (key, "gear slots"))
    for slot, item in slots.items():
        check(
            item["id"] == gear.id_of(fields[slot]) and item["ilevel"] > 0,
            (key, slot, item, fields[slot]),
        )
    for slot in ("finger", "trinket"):
        check(slots[slot + "1"]["id"] != slots[slot + "2"]["id"], (key, slot, "duplicate"))
    for slot in ("trinket1", "trinket2"):
        check(
            any(e["slot"] == slot and e["spell"] > 0 for e in data["effects"]),
            (key, slot, slots[slot], "no effect"),
        )
    ilvl = sum(v["ilevel"] for v in slots.values()) / len(slots)
    check((ilvl < minimum) == (kind == "low"), (key, kind, ilvl, minimum))
    check(
        min(data["gear"][s] for s in RATINGS) >= 0 and data["gear"][gear.primary(data)] > 0,
        (key, "bad gear stats"),
    )
    return ilvl


def check_pair(ref, item, variable, overrides):
    delta = {k: item["gear"][k] - v for k, v in ref["gear"].items() if v != item["gear"][k]}
    diff = [slot for slot, v in ref["items"].items() if item["items"][slot] != v]
    if overrides:
        check(
            not diff
            and set(delta) == set(overrides)
            and all(item["gear"][s] == v for s, v in overrides.items())
            and (variable == "primary_budget" or sum(delta.values()) == 0),
            ("bad stat pair", variable, delta),
        )
        check(
            {k: item["initial"][k] - v for k, v in ref["initial"].items() if v != item["initial"][k]}
            == delta,
            (variable, "initial stat delta"),
        )
    elif variable == "hero_choice":
        check(
            not delta and not diff and len(set(ref["ranks"]) ^ set(item["ranks"])) == 2,
            "hero pair drift",
        )
    else:
        check(
            len(diff) == 1 and ref["items"][diff[0]]["ilevel"] == item["items"][diff[0]]["ilevel"],
            "slot drift",
        )
        if variable == "tier_slot":
            check(
                len(gear.tier_slots(item)) == len(gear.tier_slots(ref)) - 1
                and any(s["pieces"] == 4 for s in item["sets"]) == (len(gear.tier_slots(ref)) == 5),
                "tier breakpoint",
            )
    return {"slots": diff, "gear": delta}


def verify_splits(key, rows):
    seen = set()
    for split in SPLITS:
        for row in rows[split]:
            signature = (row["talent_sha256"], row["gear_sha256"])
            check(signature not in seen, (key, row["id"], "duplicate effective profile"))
            seen.add(signature)
    for index, split in enumerate(SPLITS[1:], 1):
        training = rows["train"]
        earlier = [r for s in SPLITS[:index] for r in rows[s]]
        for row in rows[split]:
            for field, flag in [
                ("talent_sha256", row["kind"] in ("talent", "joint")),
                ("gear_sha256", row["kind"] != "talent"),
            ]:
                check(
                    (row[field] not in {x[field] for x in earlier})
                    if flag
                    else (row[field] in {x[field] for x in training}),
                    (key, row["id"], field),
                )
    coverage = [diversity(key, [x["ranks"] for x in rows["train"] if x["hero"] == h]) for h in (0, 1)]
    check(min(v for c in coverage for v in c.values()) >= 2, (key, "insufficient choices", coverage))
    return coverage


def generate_one(key, meta, path, minimum, seed, inspect, *, prior=None, round_index=0):
    routes = meta["heroes"]
    source = source_for(key) / "G0.simc"
    check(meta["source"] == sha(source), (key, "changed G0"))
    raw = source.read_text()
    base = (DEFAULT_DIR / key / "H0-base.simc").read_text()
    check(actions(raw) == actions(base), (key, "APL changed"))
    if meta["base_level"] < minimum and (meta["native_training"] or minimum > 338):
        base = rescale(base, max(338, minimum))
    rows = {s: [] for s in SPLITS}
    allies = {}
    for split in SPLITS:
        folder = path / split / key
        folder.mkdir(parents=True, exist_ok=True)
        if key == "evoker_augmentation":
            for ally in read(DEFAULT_DIR / key / "schema.json")["roster"][1:]:
                file = DEFAULT_DIR / key / ally["profile"]
                check(sha(file) == ally["sha256"], "changed ally")
                allies[file.name] = ally["sha256"]
                shutil.copyfile(file, folder / file.name)
            check(len(allies) == 4, "fixed team")
    start = (seed + SPECS[key] * 128) % (2**32)
    builds = [
        samples(key, routes, h, qmc.Sobol(24, seed=start + h).random_base2(9))
        if prior is None
        else continued_samples(key, routes, h, qmc.Sobol(24, seed=start + h).random_base2(11), prior)
        for h in (0, 1)
    ]
    anchors = []

    def emit(split, kind, h, text, *, variable=None, overrides=None, adjust=None):
        number = f"{split}_{len(rows[split]):03}"
        relative = f"{key}/{number}.simc"
        file = path / split / relative
        file.write_text(text)
        data = inspect(file, allies)
        if adjust is not None:
            overrides = gear.redistribute(data, adjust)
            text += "".join(f"gear_{s}={v}\n" for s, v in overrides.items())
            file.write_text(text)
            data = inspect(file, allies)
        hero = routes[h]["id"]
        check(
            actions(text) == actions(raw) and plain_fields(text)["override.bloodlust"] == "0",
            "APL or lust drift",
        )
        ilvl = checks(key, hero, text, data, minimum, kind)
        check(
            all(data["gear"][s] == v for s, v in (overrides or {}).items()),
            (key, number, "budget override"),
        )
        row = dict(
            id=number,
            profile=relative,
            profile_sha256=sha(file),
            kind=kind,
            hero=h,
            hero_id=hero,
            ilvl=ilvl,
            omnium=omnium(text),
            overrides=overrides or {},
            talent_sha256=fingerprint({str(k): v for k, v in data["ranks"].items()}),
            gear_sha256=fingerprint([data["items"], data["gear"], data["sets"], data["effects"]]),
            **data,
        )
        if variable:
            row.update(
                pair=rows[split][h]["id"],
                intervention=variable,
                delta=check_pair(anchors[h], data, variable, overrides),
            )
        row["provenance"] = (
            "stat_override"
            if overrides
            else "G0"
            if meta["native_training"] and meta["base_level"] >= minimum and kind == "s1"
            else "dbc_synthetic"
        )
        if row["provenance"] == "G0":
            check(
                plain_fields(text) == {**plain_fields(raw), "override.bloodlust": "0"},
                (key, "default build drift"),
            )
        rows[split].append(row)
        return data

    for h in (0, 1):
        anchor = emit("train", "anchor" if h else "s1", h, gear.render(base, builds[h][0]))
        anchors.append(anchor)
    for i in range(7):
        for h in (0, 1):
            text, variable, overrides = gear.paired(key, h, base, builds[h], anchors[h], i)
            emit("train", "pair", h, text, variable=variable, overrides=overrides)
    for j, method in enumerate(("lhs", "sobol")):
        points = (
            qmc.LatinHypercube(29, seed=start + 2).random(16)
            if not j
            else qmc.Sobol(29, seed=start + 3).random_base2(4)
        )
        for i, u in enumerate(points):
            h = i % 2
            talent = builds[h][2 + 8 * j + i // 2]
            text = gear.sampled(key, "train", i, base, talent, anchors[h], u, minimum)
            emit("train", method, h, text, adjust=u[24:] if i % 4 < 2 else None)
    bonus = extra_characters(key) if prior else 0
    if bonus:
        # Reserve the ordinary development and test trees before proposing
        # additional training inputs. Never select on any historic score.
        additional = [
            extra_samples(key, routes, h, qmc.Sobol(24, seed=start + 90 + h).random_base2(8),
                          builds[h], prior, bonus // 2)
            for h in (0, 1)
        ]
        import numpy as np
        gear_points = qmc.Sobol(29, seed=start + 94).random_base2(bonus.bit_length() - 1)
        # Shuffle the balanced Sobol block: parity of the digital net must
        # not become a proxy for the selected hero or attribute overrides.
        for i, u in enumerate(np.random.default_rng(start + 95).permutation(gear_points)):
            h = i % 2
            text = gear.sampled(key, "train", i, base, additional[h][i // 2], anchors[h], u, minimum)
            emit("train", "sobol", h, text, adjust=u[24:] if i % 4 < 2 else None)
    for j, split in enumerate(SPLITS[1:]):
        n = (4, 6)[j]
        pos = (18, 22)[j]
        points = qmc.LatinHypercube(29, seed=start + 4 + j).random(n * 2)
        for kind in ("talent", "gear", "joint"):
            for i in range(n):
                h = i % 2
                t = builds[h][0 if kind == "gear" else pos + i // 2 + (n // 2 if kind == "joint" else 0)]
                if kind == "talent":
                    text = gear.render(base, t)
                else:
                    u = points[i + (n if kind == "joint" else 0)]
                    text = gear.sampled(key, split, i, base, t, anchors[h], u, minimum)
                emit(split, kind, h, text)
    for i in range(6):
        h = i % 2
        emit("test", "low", h, gear.low(base, builds[h][0], minimum, i, round_index))
    return {
        "rows": rows,
        "choices": verify_splits(key, rows),
        "allies": allies,
        "g0_sha256": sha(source),
        "bonus": bonus,
    }


def run(path, minimum, seed, *, parent=None):
    check(250 <= minimum <= 344, "unsupported level floor")
    prior, round_index = {}, 0
    if parent is not None:
        from .lineage import exclusions, parent_files

        check(not path.exists(), "use an unused directory for a continuation")
        _, previous, _, _ = parent_files(parent)
        check(minimum == previous["minimum"], "cannot lower or change an inherited equipment floor")
        prior = exclusions(parent)
        round_index = len(previous.get("lineage", {}).get("ancestors", [])) + 1
    binary = sha(WORK / "inspect")
    cache = WORK / "cache" / binary
    roster = read(DEFAULT_DIR / "roster.json")["specs"]
    results = {}
    failures = []
    with probe() as run_probe:

        def inspect(file, allies):
            target = cache / (fingerprint([sha(file), allies]) + ".json")
            if not target.exists():
                write(target, run_probe(file))
            data = read(target)
            data["ranks"] = {int(k): v for k, v in data["ranks"].items()}
            return data

        for key, meta in sorted(roster.items()):
            try:
                results[key] = generate_one(
                    key,
                    meta,
                    path,
                    minimum,
                    seed,
                    inspect,
                    prior=prior.get(key),
                    round_index=round_index,
                )
                print("Verified", key, results[key]["choices"], flush=True)
            except (ValueError, RuntimeError) as e:
                failures.append(key)
                print("Rejected", key, repr(e)[:480], flush=True)
    check(not failures, failures)
    from .features import publish

    publish(path, results, minimum, seed, binary)
    if prior:
        from .lineage import reject_reuse

        for key, model in results.items():
            reject_reuse(model["rows"], prior[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "pack")
    p.add_argument("--minimum-ilvl", type=int, default=300)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--parent", type=Path)
    args = p.parse_args()
    run(args.out, args.minimum_ilvl, args.seed, parent=args.parent)
