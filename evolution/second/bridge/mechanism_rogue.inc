// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Included at the end of a staged sc_rogue.cpp. SimC binds two lethal and
// two nonlethal drivers to the actor, not separately to left and right hands.
namespace v2::mechanics {
void rogue_setup(player_t& actor, Mechanism& s) {
    auto& p = static_cast<rogue_t&>(actor);
    auto kind = [](const action_t* poison) {
        if (!poison)
            return 0;
        constexpr std::string_view names[] = {"deadly_poison_driver", "amplifying_poison_driver",
                                              "instant_poison_driver", "wound_poison_driver",
                                              "crippling_poison_driver", "numbing_poison_driver",
                                              "atrophic_poison_driver"};
        for (int i = 0; i < 7; ++i)
            if (poison->name_str == names[i])
                return i + 1;
        throw std::runtime_error("unknown rogue poison driver");
    };
    s.totals[lethal] = kind(p.active.lethal_poison);
    s.totals[lethal_second] = kind(p.active.lethal_poison_dtb);
    s.totals[utility] = kind(p.active.nonlethal_poison);
    s.totals[utility_second] = kind(p.active.nonlethal_poison_dtb);
}

void rogue(player_t& actor, MechanismFrame& m, Mechanism& s) {
    auto& p = static_cast<rogue_t&>(actor);
    auto& targets = p.sim->target_non_sleeping_list;
    const double cp = p.current_effective_cp();
    const auto rupture_duration = p.spec.rupture->duration() * (1. + cp);
    double garrotes = 0, ruptures = 0;
    for (size_t i = 0; i < std::min<size_t>(8, targets.size()); ++i) {
        auto* td = existing(p, targets[i]);
        if (!td)
            continue;
        auto* deadly = td->dots.deadly_poison; // SimC's "deadly_poison_dot"
        auto* amp = td->debuffs.amplifying_poison;
        auto* g = td->dots.garrote;
        auto* r = td->dots.rupture;
        const bool g_up = g->is_ticking(), r_up = r->is_ticking();
        const bool can_g = refresh(g), can_r = cp > 0 && refresh(r, rupture_duration);
        const auto k = 10 * i;
        m[k + 4] = left(deadly);
        m[k + 5] = fraction(amp);
        m[k + 6] = left(amp);
        m[k + 7] = can_g;
        m[k + 8] = can_r;
        m[k + 9] = snapshot(g);
        m[88 + i] = unit(deadly->current_stack(), std::max(1, deadly->max_stack));
        if (r_up && r->state) {
            const auto* state = rogue_t::cast_attack(r->current_action)->cast_state(r->state);
            m[96 + i] = unit(state->get_combo_points(), 10.);
            m[104 + i] = snapshot(r);
        }
        s.totals[paired_poison_frames] += deadly->is_ticking() && amp->check();
        s.totals[garrote_frames] += g_up;
        s.totals[rupture_frames] += r_up;
        s.totals[improved_garrote_frames] += g_up && m[k + 9] > .25f;
        s.totals[active_dots] += g_up + r_up + deadly->is_ticking();
        s.totals[refreshable_dots] += can_g + can_r + refresh(deadly);
        garrotes += g_up;
        ruptures += r_up;
    }
    for (size_t i = 0; i < 4; ++i)
        m[112 + i] = unit(s.totals[lethal + i], 7);
    m[116] = p.stealthed(STEALTH_IMPROVED_GARROTE);
    m[117] = unit(cp, 10.);
    m[118] = unit(garrotes, targets.size());
    m[119] = unit(ruptures, targets.size());
    m[120] = left(p.buffs.envenom, 12.);
    m[121] = fraction(p.buffs.kingsbane);
    m[122] = left(p.buffs.improved_garrote, 6.);
    m[123] = delta(s, deadly_hits, 10);
    m[124] = delta(s, amplifying_hits, 10);
    m[125] = delta(s, amplifying_spent, 20);
    m[126] = delta(s, amplifying_overflow, 10);
    m[127] = unit(p.talent.assassination.amplifying_poison->effectN(2).base_value(), 30);
}
} // namespace v2::mechanics
