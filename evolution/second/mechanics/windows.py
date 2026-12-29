"""Offline decision-interval analysis for training-profile diagnostics only.

Each packed element describes a single free decision, using events that have
already occurred and the selected action.  Only the offline reduction shifts
the event series.  A final observation can never borrow the next combat's data.
"""

from __future__ import annotations

import numpy as np

from .summary import ROGUE, FROST, ENH

SCHEMA = {
    ROGUE: ("garrote", "rupture", "secondary", "existing", "refresh", "explicit"),
    FROST: (
        "km_up",
        "km_new",
        "km_spend",
        "km_overflow",
        "rime_up",
        "rime_new",
        "rime_spend",
        "rime_overflow",
        "two_runes",
        "power_80",
        "power_spend",
        "wait",
    ),
    ENH: (
        "reset",
        "strike_ready",
        "mw_full",
        "mw_spend",
        "mw_overflow",
        "mw_gain",
        "tempest_up",
        "tempest_new",
        "tempest_spend",
        "tempest_overflow",
        "wait",
    ),
}


def pack_frames(spec, steps, actions):
    """One contiguous trace per arm and character, with no synthetic tail."""
    if not len(steps) or not np.all(steps["id"] == 1):
        raise ValueError("one natural-start combat expected")
    m = steps["m"]
    if spec == ROGUE:
        names = np.asarray(actions)[steps["a"]]
        target = steps["cast"]
        directed = (target >= 0) & (steps["current"] >= 0)
        g, r = (directed & (names == name) for name in ("garrote", "rupture"))
        i, t = np.arange(len(steps)), np.maximum(0, target)
        existing = (g & (m[i, 10 * t + 9] > 0)) | (r & (m[i, 104 + t] > 0))
        refresh = (g & (m[i, 10 * t + 7] > 0)) | (r & (m[i, 10 * t + 8] > 0))
        fields = (
            g,
            r,
            directed & (target != steps["current"]),
            existing,
            refresh,
            np.char.startswith(names, "target_"),
        )
    elif spec == FROST:
        fields = (
            *(m[:, i] > 0 for i in (106, 110, 111, 112, 108, 113, 114, 115)),
            m[:, 89] == 0,
            m[:, 103] >= 0.8,
            m[:, 105] > 0,
            steps["a"] == 0,
        )
    elif spec == ENH:
        fields = (
            m[:, 112] > 0,
            m[:, 108] == 0,
            m[:, 88] >= 1,
            *(m[:, i] > 0 for i in (92, 93, 91, 98, 122, 123, 124)),
            steps["a"] == 0,
        )
    else:
        raise ValueError("unsupported diagnostic")
    output = np.zeros(len(steps), dtype="<u2")
    for i, (_, mask) in enumerate(zip(SCHEMA[spec], fields, strict=True)):
        output |= mask.astype("<u2") << i
    return output


def reduce_frames(spec, bits, lengths):
    """Reproduce a table from the archived uint16 trace and raw per-combat frame counts."""
    bits = np.asarray(bits)
    lengths = np.asarray(lengths)
    fields = SCHEMA[spec]
    if (
        lengths.ndim != 1
        or not len(lengths)
        or not np.all(np.isfinite(lengths))
        or not np.all(lengths == np.floor(lengths))
        or np.any(lengths <= 0)
        or bits.ndim != 1
        or bits.dtype != np.dtype("<u2")
        or len(bits) != lengths.sum()
        or (bits >= (1 << len(fields))).any()
    ):
        raise ValueError("invalid diagnostic boundaries")
    obs = {name: (bits & (1 << i)) != 0 for i, name in enumerate(fields)}
    out = {}

    def record(label, mask, choices):
        out[label] = dict(
            n=int(mask.sum()), **{k: int((mask & v).sum()) for k, v in choices.items()}
        )

    if spec == ROGUE:
        if (obs["refresh"] & ~obs["existing"]).any() or (
            (obs["garrote"] | obs["rupture"]) & obs["explicit"]
        ).any():
            raise ValueError("impossible refresh or target action")
        for bleed in ("garrote", "rupture"):
            for kind, selected in (
                ("main", ~obs["secondary"]),
                ("secondary", obs["secondary"]),
            ):
                record(
                    bleed + "_" + kind,
                    obs[bleed] & selected,
                    dict(
                        new=~obs["existing"],
                        refresh=obs["refresh"],
                        before=obs["existing"] & ~obs["refresh"],
                    ),
                )
        return out
    valid = np.ones(len(bits), dtype=bool)
    valid[np.cumsum(lengths.astype(int)) - 1] = False

    def following(name):
        # Never wrap to the next fight, even when there is only one frame.
        return np.r_[obs[name][1:], False] & valid

    def response(label, when, resource, additional):
        record(
            label,
            when & valid,
            dict(
                wait=obs["wait"],
                spent=following(resource + "_spend"),
                overflow=following(resource + "_overflow"),
                **additional,
            ),
        )

    if spec == FROST:
        km = obs["km_up"] & obs["km_new"] & ~obs["km_spend"]
        rime = obs["rime_up"] & obs["rime_new"] & ~obs["rime_spend"]
        for label, condition in (
            ("km_lt2", km & ~obs["two_runes"]),
            ("km_ge2", km & obs["two_runes"]),
            ("km_high", km & obs["power_80"]),
            ("rime", rime),
        ):
            response(
                label,
                condition,
                "km" if label != "rime" else "rime",
                dict(power_spent=following("power_spend")),
            )
    else:
        reset = obs["reset"] & obs["strike_ready"]
        for label, condition in (
            ("reset_full", reset & obs["mw_full"]),
            ("reset_room", reset & ~obs["mw_full"]),
            ("mw_full", obs["mw_full"]),
        ):
            response(label, condition, "mw", dict(gained=following("mw_gain")))
        tempest = obs["tempest_up"] & obs["tempest_new"] & ~obs["tempest_spend"]
        response("tempest", tempest, "tempest", dict(mw_spent=following("mw_spend")))
    return out
