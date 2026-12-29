// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Included only in a staged copy of sc_shaman.cpp.
namespace v2::mechanics {
void shaman(player_t& actor, MechanismFrame& m, Mechanism& s) {
    auto& p = static_cast<shaman_t&>(actor);
    auto& b = p.buff;
    auto& c = p.cooldown;
    const auto& targets = p.sim->target_non_sleeping_list;
    double flames = 0;
    for (size_t i = 0; i < std::min<size_t>(8, targets.size()); ++i) {
        const auto* td = existing(p, targets[i]);
        if (!td)
            continue;
        const auto k = 10 * i;
        m[k + 4] = left(td->dot.flame_shock, 30.);
        m[k + 5] = refresh(td->dot.flame_shock);
        m[k + 6] = left(td->debuff.lashing_flames, 30.);
        m[k + 7] = left(td->debuff.lightning_rod);
        m[k + 8] = left(td->debuff.flametongue_attack);
        m[k + 9] = left(td->debuff.mid2_enh_2pc);
        flames += td->dot.flame_shock && td->dot.flame_shock->is_ticking();
        s.totals[refreshable_dots] += m[k + 5];
    }
    s.totals[active_dots] += flames;
    auto* mw = b.maelstrom_weapon;
    m[88] = fraction(mw);
    m[89] = unit(mw->max_stack(), 15);
    m[90] = left(mw, 45.);
    m[91] = delta(s, mw_gained, 10);
    m[92] = delta(s, mw_spent, 10);
    m[93] = delta(s, mw_overflow, 10);
    m[94] = fraction(b.stormsurge);
    m[95] = left(b.stormsurge);
    m[96] = fraction(b.stormblast);
    m[97] = left(b.stormblast);
    m[98] = fraction(b.tempest);
    m[99] = left(b.tempest, 40.);
    m[100] = left(b.hot_hand, 15.);
    m[101] = left(b.doom_winds);
    m[102] = left(b.ascendance, 30.);
    m[103] = left(b.crash_lightning);
    m[104] = left(b.primordial_storm);
    m[105] = fraction(b.whirling_fire);
    m[106] = fraction(b.lightning_strikes);
    m[107] = fraction(b.arc_discharge);
    m[108] = left(c.strike, 10.);
    m[109] = left(c.lava_lash, 15.);
    m[110] = left(c.crash_lightning, 15.);
    m[111] = unit(p.talent.elemental_tempo->effectN(3).base_value() * mw->check(), 5000);
    m[112] = delta(s, strike_resets, 3);
    m[113] = delta(s, strike_cdr, 5);
    m[114] = delta(s, lash_cdr, 5);
    m[115] = delta(s, hot_hand_extension, 5);
    m[116] = delta(s, surge_procs, 3);
    m[117] = delta(s, surge_spent, 3);
    m[118] = delta(s, surge_overflow, 3);
    m[119] = delta(s, blast_procs, 3);
    m[120] = delta(s, blast_spent, 3);
    m[121] = delta(s, blast_overflow, 3);
    m[122] = delta(s, tempest_procs, 3);
    m[123] = delta(s, tempest_spent, 3);
    m[124] = delta(s, tempest_overflow, 3);
    m[125] = delta(s, hot_hand_procs, 3);
    m[126] = fraction(b.converging_storms);
    m[127] = unit(flames, targets.size());
    s.totals[mw_at_cap_frames] += mw->at_max_stacks();
    s.totals[hot_hand_frames] += b.hot_hand->check() > 0;
    s.totals[doom_winds_frames] += b.doom_winds->check() > 0;
}
} // namespace v2::mechanics
