// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Included only in a staged copy of sc_death_knight.cpp.
namespace v2::mechanics {
void death_knight(player_t& actor, MechanismFrame& m, Mechanism& s) {
    auto& p = static_cast<death_knight_t&>(actor);
    auto& runes = p._runes;
    const auto& targets = p.sim->target_non_sleeping_list;
    const auto frost = p.specialization() == DEATH_KNIGHT_FROST;
    for (size_t i = 0; i < std::min<size_t>(8, targets.size()); ++i) {
        auto* td = existing(p, targets[i]);
        if (!td)
            continue;
        const auto k = 10 * i;
        const dot_t* disease = frost ? td->dot.frost_fever : td->dot.virulent_plague;
        m[k + 4] = left(disease, 36.);
        m[k + 5] = refresh(disease);
        s.totals[active_dots] += disease && disease->is_ticking();
        s.totals[refreshable_dots] += m[k + 5];
        if (frost) {
            m[k + 6] = fraction(td->debuff.razorice);
            m[k + 7] = left(td->debuff.razorice);
            m[k + 8] = fraction(td->debuff.reapers_mark);
            m[k + 9] = left(td->debuff.reapers_mark);
        } else {
            m[k + 6] = left(td->dot.dread_plague, 36.);
            m[k + 7] = refresh(td->dot.dread_plague);
            m[k + 8] = left(td->dot.undeath);
            m[k + 9] = left(td->debuff.soul_reaper);
        }
    }
    // The actual helper behind rune.time_to_N uses just the currently
    // regenerating runes and the current haste coefficient. Its only scratch
    // storage is an internal vector of sorted rune pointers.
    for (unsigned n = 1; n <= 6; ++n)
        m[87 + n] = unit(runes.time_to_regen(n).total_seconds(), 20.);
    m[94] = unit(runes.runes_regenerating(), 3);
    m[95] = unit(runes.runes_depleted(), 3);
    m[96] = unit(p.runes_per_second(), .5);
    m[97] = unit(runes.runes_full(), 6);
    m[98] = runes.waste_start >= timespan_t::zero() ?
        unit((p.sim->current_time() - runes.waste_start).total_seconds(), 10.) : 0;
    m[99] = delta(s, runes_filled, 6);
    m[100] = delta(s, runes_granted, 6);
    m[101] = delta(s, runes_overflow, 6);
    m[102] = delta(s, runes_spent, 6);
    m[103] = unit(p.resources.current[RESOURCE_RUNIC_POWER], p.resources.max[RESOURCE_RUNIC_POWER]);
    s.totals[runic_power_overflow] = p.iteration_resource_overflowed[RESOURCE_RUNIC_POWER];
    s.totals[runic_power_spent] = p.iteration_resource_lost[RESOURCE_RUNIC_POWER];
    s.totals[rune_idle_frames] += runes.runes_full() > 3;
    m[104] = delta(s, runic_power_overflow, 50);
    m[105] = delta(s, runic_power_spent, 100);
    auto& b = p.buffs;
    if (!frost) {
        m[106] = fraction(b.sudden_doom);
        m[107] = left(b.sudden_doom);
        m[108] = left(b.dark_transformation, 30.);
        m[109] = left(b.runic_corruption, 10.);
        m[110] = left(p.cooldown.army_of_the_dead, 120.);
        m[111] = left(p.cooldown.putrefy);
        m[112] = left(p.cooldown.soul_reaper);
        return;
    }
    m[106] = fraction(b.killing_machine);
    m[107] = left(b.killing_machine);
    m[108] = fraction(b.rime);
    m[109] = left(b.rime);
    m[110] = delta(s, km_procs, 3);
    m[111] = delta(s, km_spent, 3);
    m[112] = delta(s, km_overflow, 3);
    m[113] = delta(s, rime_procs, 3);
    m[114] = delta(s, rime_spent, 3);
    m[115] = delta(s, rime_overflow, 3);
    m[116] = left(b.pillar_of_frost);
    m[117] = left(p.cooldown.pillar_of_frost, 60.);
    m[118] = left(b.empower_rune_weapon);
    m[119] = left(p.cooldown.empower_rune_weapon, 120.);
    m[120] = left(b.remorseless_winter);
    m[121] = left(b.breath_of_sindragosa, 30.);
    m[122] = fraction(b.gathering_storm);
    m[123] = fraction(b.killing_streak);
    m[124] = fraction(b.bonegrinder_crit);
    m[125] = left(b.bonegrinder_frost);
    m[126] = left(p.cooldown.frostwyrms_fury, 120.);
    m[127] = fraction(b.icy_onslaught);
    s.totals[pillar_frames] += b.pillar_of_frost->check() > 0;
    s.totals[km_at_cap_frames] += m[106] == 1;
    s.totals[rime_at_cap_frames] += m[108] == 1;
}
} // namespace v2::mechanics
