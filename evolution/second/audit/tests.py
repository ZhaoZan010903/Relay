"""Checks of observation boundaries on real teacher traces. No model training."""

import numpy as np

from ..bridge.engine import check
from .columns import rounded


def check_history(trace):
    """Each frame must contain only earlier non-forced decisions, newest first."""
    mask = trace["mask"]
    indices = np.flatnonzero((mask & (mask - 1)) != 0)
    recent = trace[indices]
    events = np.zeros((len(indices) + 1, 8), dtype="<f4")
    events[1:, 0] = recent["a"]
    events[2:, 1] = np.diff(recent["z"][:, 0])
    events[1:, 2:7] = recent["z"][:, 1:6]
    events[1:, 7] = 1
    count = np.searchsorted(indices, np.arange(len(trace)), side="left")
    for t in range(12):
        check(
            np.array_equal(trace["hist"][:, t], events[np.maximum(count - t, 0)]),
            ("history mismatch", t),
        )
    check(
        np.array_equal(trace["label"], trace["a"])
        and not any(np.any(trace[k]) for k in ("prior", "target", "q", "value")),
        "teacher output channel",
    )
    return len(indices)


def horizons(names, x, z, duration):
    time = x[:, 0]
    check(np.array_equal(z[:, 0], time), "elapsed disagreement")
    left = np.maximum(0, duration - time)
    hp = [i for i, n in enumerate(names) if n.startswith("target_") and n.endswith("_health_pct")]
    checks = {
        "fixed_duration_nonzero": int(np.count_nonzero(x[:, 2])),
        "unbucketed_health": int(np.count_nonzero(x[:, hp] % 10)),
        "unbucketed_estimate": int(np.count_nonzero(x[:, 1] % 5)),
        "threshold_mismatch": 0,
    }
    if hp:
        known = x[:, np.array(hp) - 1] > 0
        first = np.argmax(known, axis=1)
        h = x[np.arange(len(x)), np.array(hp)[first]]
        approx = 5 * np.floor(np.floor(time / 5) * h / np.maximum(100 - h, 1) + 0.5)
        expected = np.where((time < 10) | (h >= 100) | ~known.any(axis=1), 150, np.clip(approx, 5, 360))
        checks["estimate_mismatch"] = int(np.count_nonzero(expected != x[:, 1]))
        checks["hidden_slot_hp"] = int(np.count_nonzero(x[:, hp][~known]))
    for i, n in enumerate(names):
        if n.startswith("fight_le_"):
            checks["threshold_mismatch"] += int(np.count_nonzero(x[:, i] != (x[:, 1] <= float(n[9:]))))
    # Look for columns that reproduce exact future seconds anywhere else in x or z.
    exact = []
    for group, array in (("x", x), ("z", z)):
        for j in np.flatnonzero(np.all(np.abs(array - left[:, None]) < 0.002, axis=0)):
            exact.append(f"{group}.{int(j)}")
    err = np.abs(x[:, 1] - left)
    return {
        "failed": {k: v for k, v in checks.items() if v},
        "exact_remaining_columns": exact,
        "estimate_mae_s": rounded(err.mean()),
        "estimate_p95_s": rounded(np.quantile(err, 0.95)),
        "exact_within_2ms": int(np.sum(err < 0.002)),
        "health_columns": len(hp),
        "estimate_recomputed": bool(hp),
    }


def support(schema, x, z, mask):
    fields = schema["features"]
    actions = schema["actions"]
    coverage = {}
    if "attack_power" in fields:
        check(np.allclose(z[:, 37], x[:, fields.index("attack_power")] * 1e-5), "combined attack power")
    for i in range(67, 192, 4):
        check(np.all(z[:, i] == np.floor(z[:, i])) and np.all(z[:, i] >= 0), "projectile counts")
    for i, action in enumerate(actions):
        legal = ((mask >> i) & 1).astype(bool)
        field = "legal_" + action
        if field in fields:
            check(np.array_equal(legal, x[:, fields.index(field)]), ("legal bit", action))
        if i == 0 or i > len(schema.get("direct_actions", actions[1:13])):
            continue
        pos = 64 + 4 * i
        counts = {
            "legal": int(legal.sum()),
            "rows_with_mechanism": int(np.any(z[:, pos : pos + 4] != 0, axis=1).sum()),
        }
        for name, j in zip(("execute", "gcd", "recharge", "flight"), range(4), strict=True):
            counts[name] = int(np.count_nonzero(z[:, pos + j]))
        in_flight = "in_flight_count_" + action
        if in_flight in fields:
            active = x[:, fields.index(in_flight)] > 0
            counts["in_flight_rows"] = int(active.sum())
            counts["flight_zero_while_active"] = int(np.sum(active & (z[:, pos + 3] == 0)))
        coverage[action] = counts
    aura = {}
    for i, name in enumerate(schema.get("buffs", [])[:20]):
        field = "buff_" + name + "_up"
        if field in fields:
            active = x[:, fields.index(field)] > 0
            if active.any() and not np.any(z[active, 44 + i]):
                aura[name] = int(active.sum())
    return {
        "skills": coverage,
        "buff_value_zero_despite_active": aura,
        "buff_value_slots_truncated": schema.get("buffs", [])[20:],
        "legal_bits_checked": sum("legal_" + a in fields for a in actions),
    }
