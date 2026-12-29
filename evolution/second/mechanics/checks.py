"""Consistency checks on free-decision frames and independent per-fight counters."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .summary import ENH, FROST, INDEX, ROGUE, UNHOLY


def require(value, message):
    if not value:
        raise ValueError(message)


def inspect_trace(result, schema, spec):
    """Check an ordinary learn trace. Return additive observations for reporting."""
    steps = result.steps
    require(
        result.mechanism is not None and steps is not None and len(steps),
        "missing diagnostics",
    )
    x, m = steps["x"], steps["m"]
    values = result.mechanism["counters"]
    actions = np.asarray(schema["actions"])[steps["a"]]
    field = {name: i for i, name in enumerate(schema["features"])}
    require(
        np.isfinite(m).all() and np.all((m >= 0) & (m <= 1)), "mechanism outside [0,1]"
    )
    require(np.isfinite(values).all() and np.all(values >= 0), "invalid counters")
    require(
        np.array_equal(
            np.bincount(steps["id"], minlength=len(values) + 1)[1:], values[:, 0]
        ),
        "free frame count",
    )
    local = m[:, :80].reshape(-1, 8, 10)
    live = steps["entity"] >= 0
    current = np.arange(8)[None, :] == steps["current"][:, None]
    require(not local[~live].any(), "unoccupied target has features")
    require(np.array_equal(local[:, :, 0], current), "current target misaligned")
    require(np.array_equal(live.sum(1), m[:, 80] * 8), "target count misaligned")
    require(np.array_equal(local[:, :, 2].sum(1), m[:, 81] * 8), "add count misaligned")
    require(
        np.allclose(local[:, :, 1] * 10, np.rint(local[:, :, 1] * 10)),
        "unbucketed health",
    )
    require(
        not local[:, :, 1][local[:, :, 2] > 0].any(), "synthetic add health exposed"
    )
    require(
        np.all(local[:, :, 3] * 60 <= x[:, :1] + 0.002),
        "target age exceeds elapsed time",
    )
    require(np.sum(values[:, INDEX["target_frames"]]) == live.sum(), "target counter")
    for i in np.unique(steps["id"]):
        rows = steps["id"] == i
        ids = steps["entity"][rows]
        times = x[rows, 0]
        ages = local[rows, :, 3] * 60
        for entity in np.unique(ids[ids >= 0]):
            r, col = np.where(ids == entity)
            age = ages[r, col]
            # An actor cannot grow older before it exists or lose age between decisions.
            expected = np.minimum(60, age[0] + times[r] - times[r[0]])
            require(np.allclose(age, expected, atol=0.003), "unstable target lifetime")
    switches = np.char.startswith(actions, "target_")
    has_target = (steps["cast"] >= 0) & ~switches
    other = has_target & (steps["current"] >= 0) & (steps["cast"] != steps["current"])
    stats = Counter(
        free=len(steps),
        wait=int((steps["a"] == 0).sum()),
        casts_with_enemy=int(has_target.sum()),
        casts_to_secondary=int(other.sum()),
        explicit_target_actions=int(switches.sum()),
        add_target_frames=int(local[:, :, 2].sum()),
    )
    if spec == ROGUE:
        drivers = values[steps["id"] - 1, 9:13]
        require(np.allclose(m[:, 112:116] * 7, drivers), "poison drivers changed")
        g = np.stack(
            [x[:, field[f"target_{i}_dot_garrote_stack"]] for i in range(1, 9)], 1
        )
        r = np.stack(
            [x[:, field[f"target_{i}_dot_rupture_stack"]] for i in range(1, 9)], 1
        )
        require(np.array_equal(g > 0, local[:, :, 9] > 0), "garrote snapshot mismatch")
        require(np.array_equal(r > 0, m[:, 104:112] > 0), "rupture snapshot mismatch")
        require(
            not (local[:, :, 7] > g).any() and not (local[:, :, 8] > r).any(),
            "refresh on missing bleed",
        )
        require(
            np.all(
                values[:, INDEX["amplifying_spent"]]
                <= values[:, INDEX["amplifying_hits"]]
            ),
            "poison balance",
        )
        require(
            np.all(
                values[:, INDEX["deadly_instant"]] <= values[:, INDEX["deadly_hits"]]
            ),
            "deadly balance",
        )
        stats.update(
            deadly_target_frames=int((m[:, 88:96] > 0).sum()),
            amplifying_target_frames=int((local[:, :, 5] > 0).sum()),
            combined_poison_target_frames=int(
                ((m[:, 88:96] > 0) & (local[:, :, 5] > 0)).sum()
            ),
            garrote_refresh_windows=int(local[:, :, 7].sum()),
            rupture_refresh_windows=int(local[:, :, 8].sum()),
            legacy_deadly_nonzero=int(
                sum(
                    np.count_nonzero(x[:, field[f"target_{i}_dot_deadly_poison_stack"]])
                    for i in range(1, 9)
                )
            ),
        )
        require(
            stats["combined_poison_target_frames"]
            == values[:, INDEX["paired_poison_frames"]].sum(),
            "poison occupancy mismatch",
        )
        for spell, stack, j in (("garrote", g, 7), ("rupture", r, 8)):
            casts = np.where(has_target & (actions == spell))[0]
            targets = steps["cast"][casts]
            stats[f"{spell}_new"] = int((stack[casts, targets] == 0).sum())
            stats[f"{spell}_within_window"] = int(local[casts, targets, j].sum())
            stats[f"{spell}_before_window"] = int(
                ((stack[casts, targets] > 0) & (local[casts, targets, j] == 0)).sum()
            )
    elif spec in (FROST, UNHOLY):
        timers = m[:, 88:94] * 20
        ready = x[:, field["rune_current"]]
        require(np.all(np.diff(timers, axis=1) >= -0.00001), "rune timers not ordered")
        require(np.allclose(m[:, 97] * 6, ready), "rune count mismatch")
        require(
            np.all(timers[np.arange(1, 7)[None, :] <= ready[:, None]] == 0),
            "available rune has a timer",
        )
        require(
            np.allclose((m[:, 94] + m[:, 95]) * 3 + ready, 6), "rune slot accounting"
        )
        require(np.all(m[:, 96] > 0), "missing rune recovery coefficient")
        require(
            np.all(
                values[:, INDEX["runes_filled"]] >= values[:, INDEX["runes_granted"]]
            ),
            "invalid rune grant count",
        )
        require(
            np.allclose(result.metrics["spent"][:, 0], values[:, INDEX["runes_spent"]]),
            "rune spend mismatch",
        )
        require(
            np.allclose(
                result.metrics["gained"][:, 0], values[:, INDEX["runes_filled"]]
            ),
            "rune gain mismatch",
        )
        stats.update(
            legacy_rune_regen_nonzero=int(np.count_nonzero(x[:, field["rune_regen"]])),
            recovering_frames=int((timers[:, -1] > 0).sum()),
            two_runes_waiting_frames=int((timers[:, 1] > 0).sum()),
        )
        if spec == FROST:
            for key, buff, slot in (
                ("km", "killing_machine", 106),
                ("rime", "rime", 108),
            ):
                require(
                    np.array_equal(m[:, slot] > 0, x[:, field[f"buff_{buff}_up"]] > 0),
                    "proc status " + key,
                )
                require(
                    np.all(
                        values[:, INDEX[f"{key}_spent"]]
                        + values[:, INDEX[f"{key}_overflow"]]
                        <= values[:, INDEX[f"{key}_procs"]]
                    ),
                    "proc accounting " + key,
                )
            stats.update(
                obliterate_without_km=int(
                    ((actions == "obliterate") & (m[:, 106] == 0)).sum()
                ),
                howling_blast_without_rime=int(
                    ((actions == "howling_blast") & (m[:, 108] == 0)).sum()
                ),
            )
    elif spec == ENH:
        stacks = x[:, field["buff_maelstrom_weapon_stack"]]
        require(
            np.allclose(m[:, 88] * m[:, 89] * 15, stacks), "maelstrom weapon mismatch"
        )
        require(
            np.all(values[:, INDEX["mw_spent"]] <= values[:, INDEX["mw_gained"]]),
            "maelstrom weapon balance",
        )
        require(
            np.all(
                values[:, INDEX["tempest_spent"]] <= values[:, INDEX["tempest_procs"]]
            ),
            "tempest balance",
        )
        stats.update(
            legacy_maelstrom_nonzero=int(
                np.count_nonzero(x[:, field["maelstrom_current"]])
            ),
            mw_positive_frames=int((stacks > 0).sum()),
            mw_overflow_intervals=int((m[:, 93] > 0).sum()),
            lava_lash_during_hot_hand=int(
                ((actions == "lava_lash") & (m[:, 100] > 0)).sum()
            ),
            lightning_under_five=int(
                (
                    np.isin(actions, ["lightning_bolt", "chain_lightning"])
                    & (stacks < 5)
                ).sum()
            ),
        )
    return stats, Counter(actions.tolist())
