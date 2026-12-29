"""Generate a model's 128 field names and scale divisors without SimC."""

SPECIAL_DOTS = {
    "druid_balance": ["moonfire", "sunfire", "fungal_growth"],
    "druid_feral": ["rake", "rip", "lunar_inspiration", "moonfire", "bloodseeker_vines"],
    "mage_fire": ["ignite"],
    "rogue_subtlety": ["goremaws_bite"],
    "warlock_affliction": ["agony", "corruption", "unstable_affliction", "wither", "seed_of_corruption"],
}
MARKS = {
    "demon_hunter_havoc": "essence_break",
    "evoker_augmentation": "temporal_wound",
    "hunter_marksmanship": "spotters_mark",
    "hunter_survival": "sentinels_mark",
    "mage_arcane": "touch_of_the_magi",
    "mage_frost": "freezing",
    "paladin_retribution": "execution_sentence_debuff",
    "rogue_outlaw": "fazed",
    "rogue_subtlety": "deathstalkers_mark",
    "shaman_elemental": "lightning_rod",
    "warlock_demonology": "doom",
    "warlock_destruction": "havoc",
    "warrior_arms": "colossus_smash",
}


def describe(key, schema):
    """Return ordered [{name, scale}] for m. field = clamp(measure / scale, 0, 1)."""
    fields = [{"name": f"reserved_{i}", "scale": 1} for i in range(128)]

    def put(start, rows, prefix=""):
        for i, row in enumerate(rows, start):
            name, scale = (row, 1) if isinstance(row, str) else row
            fields[i] = {"name": prefix + name, "scale": scale}

    local = ["current", ("health_bucket_pct", 100), "is_add", ("age_s", 60)]
    put(
        80,
        [
            ("targets", 8),
            ("adds", 8),
            ("gcd_s", 2),
            "moving",
            ("cast_s", 6),
            ("channel_s", 8),
            ("channel_next_tick_s", 4),
            ("channel_ticks", 16),
        ],
    )
    if key == "rogue_assassination":
        local += [
            ("deadly_poison_dot_s", 20),
            "amplifying_poison_fraction",
            ("amplifying_poison_s", 20),
            "garrote_refreshable",
            "rupture_refreshable",
            ("garrote_snapshot", 4),
        ]
        for i in range(8):
            put(88 + i, ["deadly_poison_fraction"], f"target_{i + 1}_")
            put(96 + i, [("rupture_combo_points", 10)], f"target_{i + 1}_")
            put(104 + i, [("rupture_snapshot", 4)], f"target_{i + 1}_")
        put(
            112,
            [
                ("lethal_kind", 7),
                ("second_lethal_kind", 7),
                ("utility_kind", 7),
                ("second_utility_kind", 7),
                "improved_garrote",
                ("effective_combo_points", 10),
                "garrote_coverage",
                "rupture_coverage",
                ("envenom_s", 12),
                "kingsbane_fraction",
                ("improved_garrote_s", 6),
                ("delta_deadly_hits", 10),
                ("delta_amplifying_hits", 10),
                ("delta_amplifying_spent", 20),
                ("delta_amplifying_overflow", 10),
                ("amplifying_consume_threshold", 30),
            ],
        )
    elif key in ("death_knight_frost", "death_knight_unholy"):
        put(88, [(f"rune_time_to_{i}_s", 20) for i in range(1, 7)])
        put(
            94,
            [
                ("runes_regenerating", 3),
                ("runes_depleted", 3),
                ("runes_per_second", 0.5),
                ("runes_ready", 6),
                ("rune_idle_s", 10),
                ("delta_runes_filled", 6),
                ("delta_runes_granted", 6),
                ("delta_runes_overflow", 6),
                ("delta_runes_spent", 6),
                "runic_power_fraction",
                ("delta_runic_power_overflow", 50),
                ("delta_runic_power_spent", 100),
            ],
        )
        if key == "death_knight_frost":
            local += [
                ("frost_fever_s", 36),
                "frost_fever_refreshable",
                "razorice_fraction",
                ("razorice_s", 20),
                "reapers_mark_fraction",
                ("reapers_mark_s", 20),
            ]
            put(
                106,
                [
                    "km_fraction",
                    ("km_s", 20),
                    "rime_fraction",
                    ("rime_s", 20),
                    ("delta_km_procs", 3),
                    ("delta_km_spent", 3),
                    ("delta_km_overflow", 3),
                    ("delta_rime_procs", 3),
                    ("delta_rime_spent", 3),
                    ("delta_rime_overflow", 3),
                    ("pillar_s", 20),
                    ("pillar_cd_s", 60),
                    ("empower_rune_weapon_s", 20),
                    ("empower_rune_weapon_cd_s", 120),
                    ("remorseless_winter_s", 20),
                    ("breath_of_sindragosa_s", 30),
                    "gathering_storm_fraction",
                    "killing_streak_fraction",
                    "bonegrinder_crit_fraction",
                    ("bonegrinder_frost_s", 20),
                    ("frostwyrms_fury_cd_s", 120),
                    "icy_onslaught_fraction",
                ],
            )
        else:
            local += [
                ("virulent_plague_s", 36),
                "virulent_plague_refreshable",
                ("dread_plague_s", 36),
                "dread_plague_refreshable",
                ("undeath_s", 20),
                ("soul_reaper_s", 20),
            ]
            put(
                106,
                [
                    "sudden_doom_fraction",
                    ("sudden_doom_s", 20),
                    ("dark_transformation_s", 30),
                    ("runic_corruption_s", 10),
                    ("army_of_the_dead_cd_s", 120),
                    ("putrefy_cd_s", 20),
                    ("soul_reaper_cd_s", 20),
                ],
            )
    elif key == "shaman_enhancement":
        local += [
            ("flame_shock_s", 30),
            "flame_shock_refreshable",
            ("lashing_flames_s", 30),
            ("lightning_rod_s", 20),
            ("flametongue_attack_s", 20),
            ("burning_core_s", 20),
        ]
        put(
            88,
            [
                "mw_fraction",
                ("mw_max", 15),
                ("mw_s", 45),
                ("delta_mw_gained", 10),
                ("delta_mw_spent", 10),
                ("delta_mw_overflow", 10),
                "stormsurge_fraction",
                ("stormsurge_s", 20),
                "stormblast_fraction",
                ("stormblast_s", 20),
                "tempest_fraction",
                ("tempest_s", 40),
                ("hot_hand_s", 15),
                ("doom_winds_s", 20),
                ("ascendance_s", 30),
                ("crash_lightning_s", 20),
                ("primordial_storm_s", 20),
                "whirling_fire_fraction",
                "lightning_strikes_fraction",
                "arc_discharge_fraction",
                ("strike_cd_s", 10),
                ("lava_lash_cd_s", 15),
                ("crash_lightning_cd_s", 15),
                ("elemental_tempo_at_current_stacks_ms", 5000),
                ("delta_strike_resets", 3),
                ("delta_strike_cdr_s", 5),
                ("delta_lash_cdr_s", 5),
                ("delta_hot_hand_extension_s", 5),
            ],
        )
        put(
            116,
            [
                (f"delta_{key}_{event}", 3)
                for key in ("surge", "blast", "tempest")
                for event in ("procs", "spent", "overflow")
            ],
        )
        put(125, [("delta_hot_hand_procs", 3), "converging_storms_fraction", "flame_shock_coverage"])
    else:
        dots = SPECIAL_DOTS.get(key, schema.get("dots", []))
        if len(dots) > 8:
            raise ValueError("unsupported dot layout")
        local += [(f"{name}_s", 36) for name in dots[:6]]
        if key in MARKS:
            for i in range(8):
                put(i * 10 + 8, [f"{MARKS[key]}_fraction", (f"{MARKS[key]}_s", 30)], f"target_{i + 1}_")
        put(88, [f"target_{i}_dot_coverage" for i in range(1, 9)])
        put(96, [f"target_{i}_refreshable_share" for i in range(1, 9)])
        put(104, [f"{name}_coverage" for name in dots])
        put(112, [f"{name}_refreshable_share" for name in dots])
        put(
            120,
            [
                "buff_share",
                "buff_capped_share",
                "buff_expiring_share",
                "skill_recovering_share",
                ("next_ready_s", 10),
                "queued",
            ],
        )
        put(
            126,
            [("rake_snapshot", 4), ("rip_snapshot", 4)]
            if key == "druid_feral"
            else [("active_pets", 10), ("bloodlust_s", 40)],
        )
    for i in range(8):
        put(i * 10, local, f"target_{i + 1}_")
    if len({r["name"] for r in fields}) != 128:
        raise ValueError(f"non-unique m schema: {key}")
    return fields
