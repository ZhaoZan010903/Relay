"""Summaries from numeric evidence alone. No engine, models or profiles needed."""

import numpy as np

# Wire order is v2::mechanics::Counter in bridge/mechanism.hpp, checked in tests.
NAMES = (
    "frames",
    "target_frames",
    "add_frames",
    "active_dots",
    "refreshable_dots",
    "channels",
    "casts",
    "max_targets",
    "apply_poison",
    "lethal",
    "lethal_second",
    "utility",
    "utility_second",
    "deadly_hits",
    "deadly_instant",
    "amplifying_hits",
    "amplifying_spent",
    "amplifying_overflow",
    "paired_poison_frames",
    "garrote_frames",
    "rupture_frames",
    "improved_garrote_frames",
    "last_deadly_at",
    "last_amplifying_at",
    "km_procs",
    "km_overflow",
    "km_spent",
    "rime_procs",
    "rime_overflow",
    "rime_spent",
    "runes_filled",
    "runes_granted",
    "runes_overflow",
    "runes_spent",
    "rune_idle_frames",
    "runic_power_overflow",
    "pillar_frames",
    "km_at_cap_frames",
    "rime_at_cap_frames",
    "runic_power_spent",
    "mw_gained",
    "mw_spent",
    "mw_overflow",
    "surge_procs",
    "surge_overflow",
    "surge_spent",
    "strike_resets",
    "strike_cdr",
    "lash_cdr",
    "hot_hand_frames",
    "tempest_procs",
    "tempest_spent",
    "blast_spent",
    "hot_hand_procs",
    "doom_winds_frames",
    "blast_procs",
    "mw_at_cap_frames",
    "tempest_overflow",
    "blast_overflow",
    "hot_hand_extension",
    "first_deadly_at",
    "first_amplifying_at",
    "poison_instant_hits",
    "poison_wound_hits",
)
INDEX = {k: i for i, k in enumerate(NAMES)}
POISONS = ("none", "deadly", "amplifying", "instant", "wound", "crippling", "numbing", "atrophic")
ROGUE = "rogue_assassination"
FROST = "death_knight_frost"
UNHOLY = "death_knight_unholy"
ENH = "shaman_enhancement"
SPECIALIZED = (ROGUE, FROST, ENH)
CATEGORIES = ("lethal", "lethal_second", "utility", "utility_second")
TIMES = ("first_deadly_at", "first_amplifying_at", "last_deadly_at", "last_amplifying_at")


def _names(spec):
    if spec == ROGUE:
        return NAMES[:24] + NAMES[60:]
    if spec in (FROST, UNHOLY):
        return NAMES[:8] + NAMES[24:40]
    if spec == ENH:
        return NAMES[:8] + NAMES[40:60]
    return NAMES[:8]


def _ratio(num, denom):
    return float(num / denom) if denom else None


def summarize(values, spec):
    """Aggregate [fights, 64] raw counters. Missing denominators give JSON null.

    An observation is one free decision, independent of trace recording mode.
    Event counters include events between decisions and the native prefix.
    """
    a = np.asarray(values)
    if a.dtype.names and "counters" in a.dtype.names:
        a = a["counters"]
    if a.ndim != 2 or a.shape[1] != len(NAMES) or not len(a):
        raise ValueError("expected at least one complete 64-column fight")
    if a.dtype.kind not in "uif" or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("invalid mechanism evidence")
    a = a.astype(np.float64, copy=False)
    count = len(a)
    totals = {
        k: float(a[:, INDEX[k]].sum())
        for k in _names(spec)
        if k not in CATEGORIES + TIMES + ("max_targets",)
    }
    per_fight = {k: v / count for k, v in totals.items()}
    per_fight["max_targets"] = float(a[:, INDEX["max_targets"]].mean())
    rates = {
        "add_target_share": _ratio(totals["add_frames"], totals["target_frames"]),
        "dots_per_target": _ratio(totals["active_dots"], totals["target_frames"]),
        "refreshable_dot_share": _ratio(totals["refreshable_dots"], totals["active_dots"]),
        "channel_share": _ratio(totals["channels"], totals["frames"]),
        "cast_share": _ratio(totals["casts"], totals["frames"]),
    }
    result = {
        "fights": count,
        "totals": totals,
        "per_fight": per_fight,
        "rates": rates,
        "peak_targets": int(a[:, INDEX["max_targets"]].max()),
    }
    if spec == ROGUE:
        drivers = a[:, [INDEX[name] for name in CATEGORIES]]
        if np.any(drivers >= len(POISONS)) or np.any(drivers != np.floor(drivers)):
            raise ValueError("unknown poison driver")
        combos, multiplicity = np.unique(drivers.astype(int), axis=0, return_counts=True)
        result["loadouts"] = [
            {**{k: POISONS[v] for k, v in zip(CATEGORIES, row, strict=True)}, "fights": int(n)}
            for row, n in zip(combos, multiplicity, strict=True)
        ]
        deadly = a[:, INDEX["deadly_hits"]] > 0
        amp = a[:, INDEX["amplifying_hits"]] > 0
        result["both_triggered_fights"] = int((deadly & amp).sum())
        for k in TIMES:
            observed = a[deadly if "deadly" in k else amp, INDEX[k]]
            per_fight[k] = float(observed.mean()) if len(observed) else None
        for key in ("garrote", "rupture", "paired_poison"):
            rates[f"{key}_target_share"] = _ratio(totals[f"{key}_frames"], totals["target_frames"])
        rates["improved_garrote_share"] = _ratio(
            totals["improved_garrote_frames"], totals["garrote_frames"]
        )
        rates["amplifying_overflow_share"] = _ratio(
            totals["amplifying_overflow"], totals["amplifying_hits"]
        )
    if spec in (FROST, UNHOLY):
        rates["rune_idle_share"] = _ratio(totals["rune_idle_frames"], totals["frames"])
        rates["rune_grant_overflow_share"] = _ratio(
            totals["runes_overflow"], totals["runes_granted"] + totals["runes_overflow"]
        )
    if spec == ENH:
        rates["mw_overflow_share"] = _ratio(
            totals["mw_overflow"], totals["mw_gained"] + totals["mw_overflow"]
        )
    for key in {FROST: ("km", "rime"), ENH: ("surge", "blast", "tempest")}.get(spec, ()):
        rates[f"{key}_overflow_share"] = _ratio(totals[f"{key}_overflow"], totals[f"{key}_procs"])
    for key in {
        FROST: ("km_at_cap", "rime_at_cap", "pillar"),
        ENH: ("mw_at_cap", "hot_hand", "doom_winds"),
    }.get(spec, ()):
        rates[f"{key}_share"] = _ratio(totals[f"{key}_frames"], totals["frames"])
    return result
