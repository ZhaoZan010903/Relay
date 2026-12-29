// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Pinned SimC foreground abilities. Per-skill authorization is independent of
// which APL line is active, of its predicates, and of the teacher's decision.
bool direct_cast(const player_t& p, const action_t& a) {
    const std::string_view signature(a.signature_str);
    const auto k = signature.substr(0, signature.find(','));
    switch (p.specialization()) {
    case DRUID_BALANCE:
        return k == "moonfire" || k == "sunfire";
    case DRUID_FERAL:
        return k == "rake" || k == "rip" || k == "ferocious_bite" || k == "moonfire_cat" ||
               k == "primal_wrath" || k == "shadowmeld";
    case ROGUE_ASSASSINATION:
        return k == "garrote" || k == "rupture" || k == "crimson_tempest";
    case PRIEST_SHADOW:
        return k == "mind_blast" || k == "mind_flay" || k == "mind_flay_insanity" ||
               k == "shadow_word_pain" || k == "shadow_word_madness" || k == "shadow_word_death" ||
               k == "tentacle_slam" || k == "vampiric_touch" || k == "void_blast" || k == "void_torrent";
    case HUNTER_BEAST_MASTERY:
        return k == "barbed_shot";
    case HUNTER_MARKSMANSHIP:
        return k == "aimed_shot" || k == "explosive_shot" || k == "moonlight_chakram" || k == "multishot";
    case HUNTER_SURVIVAL:
        return k == "raptor_strike" || k == "wildfire_bomb" || k == "moonlight_chakram" || k == "takedown";
    case WARLOCK_AFFLICTION:
        return k == "agony" || k == "seed_of_corruption" || k == "unstable_affliction" || k == "wither";
    case WARLOCK_DEMONOLOGY:
        return k == "demonbolt";
    case WARLOCK_DESTRUCTION:
        return k == "conflagrate" || k == "havoc" || k == "immolate" || k == "shadowburn" ||
               k == "soul_fire" || k == "wither";
    case SHAMAN_ELEMENTAL:
        return k == "elemental_blast" || k == "tempest" || k == "flame_shock" || k == "earth_shock";
    case DEATH_KNIGHT_FROST:
        return k == "frost_strike" || k == "obliterate" || k == "reapers_mark";
    case DEATH_KNIGHT_UNHOLY:
        return k == "death_coil" || k == "festering_strike" || k == "scourge_strike" || k == "soul_reaper";
    case EVOKER_DEVASTATION:
        return k == "disintegrate" || k == "unbound_flame" || k == "pyre" ||
               k == "fire_breath" || k == "eternity_surge";
    case EVOKER_AUGMENTATION:
        return k == "eruption" || k == "fire_breath" || k == "upheaval";
    case MONK_WINDWALKER:
        return k == "touch_of_death" || k == "rising_sun_kick" || k == "tiger_palm" ||
               k == "blackout_kick" || k == "rushing_wind_kick" || k == "fists_of_fury" ||
               k == "spinning_crane_kick" || k == "celestial_conduit" || k == "zenith_stomp" ||
               k == "touch_of_karma" || k == "invoke_xuen_the_white_tiger" || k == "zenith";
    default:
        return false;
    }
}

struct Destinations {
    std::array<std::uint8_t, 64> mask{};
    std::array<player_t*, 8> actors{};
    std::array<int, 8> entity{};
    // Allocate local IDs on first observation. SimC can reuse an actor pointer
    // after demise; actor_spawn_index changes on every new arise().
    std::vector<int> spawns;
    int current = -1;
    player_t* primary = nullptr;

    int slot(const player_t* target) const {
        if (target)
            for (int i = 0; i < 8; ++i)
                if (actors[i] == target && target->actor_spawn_index == spawns[entity[i]])
                    return i;
        return -1;
    }
    void read(player_t& p, Mask legal, std::span<action_t* const> available, Mask secondary_only) {
        actors.fill(nullptr);
        entity.fill(-1);
        mask.fill(0);
        const auto& live = p.sim->target_non_sleeping_list;
        if (live.size() > 8 || available.size() > 64 || (secondary_only & ~legal))
            throw std::runtime_error("invalid enemy layout");
        for (unsigned t = 0; t < live.size(); ++t) {
            auto* e = live[t];
            if (!e || !e->is_enemy() || e->is_sleeping())
                throw std::runtime_error("inactive enemy");
            actors[t] = e;
            auto spawn = std::find(spawns.begin(), spawns.end(), e->actor_spawn_index);
            entity[t] = static_cast<int>(spawn - spawns.begin());
            if (spawn == spawns.end())
                spawns.push_back(e->actor_spawn_index);
        }
        primary = p.target;
        current = slot(primary);
        for (Mask bits = legal & ~Mask{1}; bits; bits &= bits - 1) {
            unsigned i = std::countr_zero(bits);
            if (i >= available.size()) {
                // Explicit retarget has exactly one destination encoded by its action ID.
                const auto t = i - available.size();
                if (t >= live.size() || live[t] == primary)
                    throw std::runtime_error("invalid explicit switch");
                mask[i] = 1u << t;
                continue;
            }
            auto* a = available[i];
            if (!a || a->background)
                throw std::runtime_error("unbound ability");
            if (!a->target || !a->target->is_enemy())
                continue;
            const bool directed = direct_cast(p, *a);
            if (!a->harmful && !directed)
                continue;
            // can_submit() already performed cost, queue, time, channel,
            // movement, cooldown and virtual action_ready() checks. Only call
            // target_ready() for the additional, individually audited targets.
            if (current >= 0 && !(secondary_only & (Mask{1} << i)))
                mask[i] = 1u << current;
            if (directed)
                for (unsigned t = 0; t < live.size(); ++t) {
                    auto* e = live[t];
                    if (e != primary && !(e->debuffs.invulnerable && e->debuffs.invulnerable->check()) &&
                        a->target_ready(e))
                        mask[i] |= 1u << t;
                }
            if (!mask[i])
                throw std::runtime_error("hostile action has no live destination");
        }
    }
    bool valid(Decision d) const {
        if (d.action < 0 || d.action >= 64)
            return false;
        const auto bits = mask[d.action];
        return bits ? d.cast >= 0 && d.cast < 8 && (bits & (1u << d.cast)) : d.cast == -1;
    }
};
