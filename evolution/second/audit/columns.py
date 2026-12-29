"""Feature diagnostics. Dynamic transitions never cross a fight boundary."""

from __future__ import annotations

import hashlib
import struct
import zlib
from collections import Counter

import numpy as np

from ..bridge.engine import check, digest


def rounded(value):
    return float(f"{value:.6g}")


def describe(names, values, *, ids=None, policy=None, valid=None, families=None, aliases=None):
    rows, n = values.shape
    check(rows and len(names) == n and np.isfinite(values).all(), "feature shape/finite")
    check(len(set(names)) == n, "column names")
    low = values.min(0)
    high = values.max(0)
    varied = low != high
    zero = (low == 0) & (high == 0)
    seen = {} if aliases is None else aliases
    records = []
    adjacent = None if ids is None else ids[1:] == ids[:-1]
    jumps = []
    families = families or ["all"] * n
    tags = Counter()
    unique = 0
    for j, name in enumerate(names):
        v = values[:, j]
        reserved = valid is not None and not valid[j]
        if reserved:
            check(zero[j], ("expected unbound slot", name))
        family = families[j]
        kind = "reserved" if reserved else "zero" if zero[j] else "constant"
        row = {
            "name": name,
            "min": rounded(low[j]),
            "max": rounded(high[j]),
            "nz": int(np.count_nonzero(v)),
        }
        if varied[j]:
            # Equal float32 bit patterns except for signed zero. Hash the entire series.
            key = np.asarray(v + np.float32(0), "<f4").tobytes()
            h = hashlib.sha256(key).digest()
            if h in seen:
                group, source = seen[h]
                row["same_as"] = source
                row["alias_source"] = group
                tags["duplicates"] += 1
            else:
                seen[h] = (family, name)
                unique += 1
            if ids is not None:
                dv = np.abs(np.diff(v))[adjacent]
                changes = dv[dv > 0]
                kind = "dynamic" if len(changes) else "between"
                if len(changes):
                    step = dv / (high[j] - low[j])
                    jumps.append(step)
                    row["jump"] = {
                        "changed": len(changes),
                        "over_half_span": int(np.sum(step > 0.5)),
                        "raw_p50_p95_max": [rounded(u) for u in np.quantile(changes, [0.5, 0.95, 1])],
                    }
            else:
                kind = "varied"
            if policy is not None:
                observed = v[policy]
                if len(observed) and np.ptp(observed) == 0:
                    row["constant_when_choice"] = True
                    tags["constant_when_choice"] += 1
        row["family"] = family
        row["kind"] = kind
        tags[kind] += 1
        records.append(row)
    summary = {
        "width": n,
        "varied": int(varied.sum()),
        "unique_varied": unique,
        **{
            k: tags[k]
            for k in (
                "zero",
                "constant",
                "between",
                "dynamic",
                "duplicates",
                "constant_when_choice",
                "reserved",
            )
        },
    }
    if adjacent is not None:
        summary["transitions"] = int(adjacent.sum())
        if jumps:
            sizes = np.concatenate(jumps)
            summary["jump_fraction_gt_half_span"] = rounded(np.mean(sizes > 0.5))
            summary["jump_fraction_nonzero"] = rounded(np.mean(sizes > 0))
            summary["jump_span_p50_p95_p99_max"] = [
                rounded(u) for u in np.quantile(sizes, [0.5, 0.95, 0.99, 1])
            ]
    by_group = {}
    for group in dict.fromkeys(families):
        members = [r for r in records if r["family"] == group]
        by_group[group] = {
            "width": len(members),
            "aliases": sum("same_as" in r for r in members),
            **Counter(r["kind"] for r in members),
        }
    return {"summary": summary, "groups": by_group, "columns": records}


def read_prior(folder, schema):
    path = folder / "initial.rly"
    if not path.exists():
        return None
    blob = path.read_bytes()
    n, _, _, m, tag, mode = struct.unpack_from("<6I", blob, 8)
    check(
        blob[:8] == b"RLYACT01"
        and n == len(schema["features"])
        and m == len(schema["actions"])
        and tag == schema["schema_id"]
        and mode == 0
        and zlib.crc32(blob[8:-4]) == int.from_bytes(blob[-4:], "little"),
        "prior format or checksum",
    )
    mu, inv = np.frombuffer(blob, "<f4", 2 * n, offset=32).reshape(2, n)
    check(np.isfinite(mu).all() and np.isfinite(inv).all() and (inv >= 0).all(), "prior scales")
    return digest(path), mu, inv


def scales(section, x, prior, schema, policy):
    if prior is None:
        return {"status": "cold_start"}
    from ..learner.model import residual_scale

    checksum, mu, inv = prior
    new = residual_scale(schema, mu, inv)
    check(np.all(new[inv != 0] == inv[inv != 0]), "changed non-zero prior scale")
    result = {"status": "prior", "sha256": checksum, "inv_zero": int(np.sum(inv == 0))}
    varied = np.ptp(x, axis=0) > 0
    dead = varied & (inv == 0)
    result["inv_zero_varied"] = int(dead.sum())
    result["inv_zero_within"] = sum(
        bool(dead[j]) and row["kind"] == "dynamic" for j, row in enumerate(section["columns"])
    )
    result["inv_zero_choice"] = (
        int(np.sum((np.ptp(x[policy], axis=0) > 0) & dead)) if policy.any() else 0
    )
    for label, scale in [("prior", inv), ("residual", new)]:
        raw = (x - mu) * scale
        clipped = np.clip(raw, -8, 8)
        changed = np.ptp(clipped, axis=0) > 0
        saturated = np.sum(np.abs(raw) > 8, axis=0)
        result[label] = {
            "varied": int(changed.sum()),
            "revived": int((changed & dead).sum()),
            "lost": int((varied & ~changed).sum()),
            "all_zero": int(np.sum(np.all(clipped == 0, axis=0))),
            "clip_rate": rounded(saturated.sum() / raw.size),
            "columns_clipped": int(np.count_nonzero(saturated)),
        }
        for j, row in enumerate(section["columns"]):
            row[label] = {
                "inv": rounded(scale[j]),
                "clip_rows": int(saturated[j]),
                "varied": bool(changed[j]),
            }
            row["mu"] = rounded(mu[j])
    return result


def x_family(name):
    if name.startswith(("hero_", "trait_", "talent_")):
        return "talent"
    if name.startswith(("target_", "targets")):
        return "targets"
    if name.startswith(("cd_", "cooldown_")):
        return "cooldown"
    if name.startswith(("legal_", "type_", "cost_", "resource_", "base_cast_", "trigger_gcd_")):
        return "skill"
    if name.startswith(("buff_", "debuff_")):
        return "aura"
    if name.startswith(("last_", "previous_")):
        return "history"
    if name.startswith(("in_flight_", "swing_", "cast_", "channel_")):
        return "event"
    if name.startswith(("fight_", "elapsed", "fixed_duration")):
        return "clock"
    return "other"


def z_schema(key, schema):
    names = [f"unused_{i}" for i in range(256)]
    family = ["padding"] * 256

    def put(index, name, group):
        check(family[index] == "padding", ("collision", name))
        names[index] = "z." + name
        family[index] = group

    sub = key == "rogue_subtlety"
    resources = ["energy", "combo_point"] if sub else schema["resources"]
    for i, n in enumerate(
        (
            "elapsed",
            "r1_ratio",
            "r2_ratio",
            "lust_left",
            "gcd_left",
            "targets",
            "channel_left",
            "cast_left",
            "next_channel_tick",
            "channel_duration",
            "channel_ticks",
            "queued",
            "pet_count",
            "pet_casting",
            "pet_channeling",
            "pet_min_cast_left",
        )
    ):
        if i == 2 and len(resources) < 2:
            continue
        put(i, n, "context" if i < 6 else "casting" if i < 12 else "pets")
    for k, resource in enumerate(resources):
        for i, n in enumerate(("gained", "spent", "overflow", "regen", "time_to_cap", "full")):
            put(16 + 6 * k + i, resource + "." + n, "resources")
    for i, n in enumerate(
        (
            "strength",
            "agility",
            "intellect",
            "attack_power",
            "spell_power",
            "crit",
            "haste",
            "mastery",
            "versatility",
        )
    ):
        if i in (3, 4):
            if not sub:
                put(34 + i, n + ".per_100000", "stats")
        else:
            put(34 + i, "delta." + n, "stats")
    put(43, "active_buffs", "buffs")
    for i, n in enumerate(schema.get("buffs", [])[:20]):
        put(44 + i, n + ".value", "buffs")
    direct = schema["actions"][1:13] if sub else schema["direct_actions"]
    check(direct == schema["actions"][1 : 1 + len(direct)], "direct order")
    for i, name in enumerate(direct, 1):
        for j, n in enumerate(("execute", "gcd", "full_recharge", "flight")):
            if sub and j in (0, 3):
                continue
            put(64 + 4 * i + j, name + "." + n, n)
    for target in range(8):
        dots = dict(enumerate(schema.get("dots", [])))
        if key == "druid_feral":
            dots.update({6: "lunar_inspiration", 7: "moonfire"})
        for idx, n in dots.items():
            put(192 + 8 * target + idx, f"target_{target + 1}.{n}.next_tick", "dot")
    return names, family
