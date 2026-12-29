// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
#include "mechanism_state.hpp"
#include <cstdio>
#include <stdexcept>

namespace v2 {
namespace {
using namespace mechanics;

// Native APL routing can inspect a decision and then select a fixed action
// without committing it. Retain real combat events from these intervals, but
// only count frames for actual policy choices. Frame counters are disjoint
// from event counters, including when an APL expression runs between hooks.
void restore_frame_counts(Mechanism& state) {
    for (Counter key : {frames, target_frames, add_frames, active_dots, refreshable_dots, channels,
                        casts, max_targets, paired_poison_frames, garrote_frames, rupture_frames,
                        improved_garrote_frames, rune_idle_frames, pillar_frames, km_at_cap_frames,
                        rime_at_cap_frames, hot_hand_frames, doom_winds_frames, mw_at_cap_frames})
        state.totals[key] = state.previous[key];
}

using Names = std::span<const std::string_view>;
Names tracked_dots(specialization_e spec, Names native) {
    using S = std::string_view;
    static constexpr S balance[]{"moonfire", "sunfire", "fungal_growth"};
    static constexpr S feral[]{"rake", "rip", "lunar_inspiration", "moonfire", "bloodseeker_vines"};
    static constexpr S fire[]{"ignite"};
    static constexpr S subtlety[]{"goremaws_bite"};
    static constexpr S affliction[]{"agony", "corruption", "unstable_affliction", "wither", "seed_of_corruption"};
    switch (spec) {
    case DRUID_BALANCE: return balance;
    case DRUID_FERAL: return feral;
    case MAGE_FIRE: return fire;
    case ROGUE_SUBTLETY: return subtlety;
    case WARLOCK_AFFLICTION: return affliction;
    default: return native;
    }
}

// Use the same source filter as the old observation. One local debuff pair
// fills the last free slots in layouts with at most four periodic effects.
std::string_view mark(specialization_e spec) {
    switch (spec) {
    case DEMON_HUNTER_HAVOC: return "essence_break";
    case EVOKER_AUGMENTATION: return "temporal_wound";
    case HUNTER_MARKSMANSHIP: return "spotters_mark";
    case HUNTER_SURVIVAL: return "sentinels_mark";
    case MAGE_ARCANE: return "touch_of_the_magi";
    case MAGE_FROST: return "freezing";
    case PALADIN_RETRIBUTION: return "execution_sentence_debuff";
    case ROGUE_OUTLAW: return "fazed";
    case ROGUE_SUBTLETY: return "deathstalkers_mark";
    case SHAMAN_ELEMENTAL: return "lightning_rod";
    case WARLOCK_DEMONOLOGY: return "doom";
    case WARLOCK_DESTRUCTION: return "havoc";
    case WARRIOR_ARMS: return "colossus_smash";
    default: return {};
    }
}

void shared(player_t& p, std::span<action_t* const> skills, std::span<const buff_t* const> buffs,
            Names native, MechanismFrame& m, Mechanism& state) {
    const auto dots = tracked_dots(p.specialization(), native);
    const auto debuff = mark(p.specialization());
    const auto& targets = p.sim->target_non_sleeping_list;
    const size_t n = std::min<size_t>(8, targets.size());
    for (size_t i = 0; i < n; ++i) {
        auto* enemy = targets[i];
        const auto k = 10 * i;
        unsigned active = 0, window = 0;
        for (size_t j = 0; j < dots.size(); ++j) {
            const auto* d = enemy->find_dot(dots[j], &p);
            if (!d || !d->is_ticking())
                continue;
            const bool can_refresh = refresh(d);
            ++active;
            window += can_refresh;
            if (j < 6)
                m[k + 4 + j] = left(d, 36.);
            m[104 + j] += 1;
            m[112 + j] += can_refresh;
            if (p.specialization() == DRUID_FERAL && j < 2 && enemy == p.target)
                m[126 + j] = snapshot(d);
        }
        if (!debuff.empty()) {
            const auto* b = buff_t::find(enemy, debuff, &p);
            m[k + 8] = fraction(b);
            m[k + 9] = left(b, 30.);
        }
        m[88 + i] = unit(active, dots.size());
        m[96 + i] = unit(window, dots.size());
        state.totals[active_dots] += active;
        state.totals[refreshable_dots] += window;
    }
    for (size_t j = 0; j < dots.size(); ++j) {
        m[104 + j] = unit(m[104 + j], n);
        m[112 + j] = unit(m[112 + j], n);
    }
    unsigned present = 0, full = 0, expiring = 0, recovering = 0;
    for (const auto* b : buffs) {
        if (!b || !b->check())
            continue;
        ++present;
        full += b->at_max_stacks();
        expiring += b->remains().total_seconds() <= 1.5;
    }
    double nearest = 0;
    for (const auto* a : skills) {
        if (!a || a->background || !a->cooldown || !a->cooldown->ongoing())
            continue;
        auto* cd = a->cooldown;
        ++recovering;
        const double t = (cd->recharge_event ? cd->current_charge_remains() : cd->remains()).total_seconds();
        if (t > 0 && (!nearest || t < nearest))
            nearest = t;
    }
    m[120] = unit(present, buffs.size());
    m[121] = unit(full, buffs.size());
    m[122] = unit(expiring, buffs.size());
    m[123] = unit(recovering, skills.size());
    m[124] = unit(nearest, 10.);
    m[125] = p.queueing != nullptr;
    if (p.specialization() != DRUID_FERAL) {
        m[126] = unit(p.active_pets.size(), 10.);
        m[127] = left(p.buffs.bloodlust, 40.);
    }
}
} // namespace

void Mechanism::reset(player_t& p) {
    totals.fill(0);
    previous.fill(0);
    mechanics::owner = &p;
    mechanics::counters = &totals;
#ifndef RELAY_MECHANISM_SUB
    if (p.specialization() == ROGUE_ASSASSINATION)
        mechanics::rogue_setup(p, *this);
#endif
}

void Mechanism::read(player_t& p, std::span<action_t* const> skills, std::span<const buff_t* const> buffs,
                     std::span<const std::string_view> dots, MechanismFrame& m, bool /*forced*/) {
    using namespace mechanics;
    restore_frame_counts(*this);
    const auto& targets = p.sim->target_non_sleeping_list;
    const auto now = p.sim->current_time();
    size_t n = std::min<size_t>(8, targets.size()), adds = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto* enemy = targets[i];
        const auto k = 10 * i;
        m[k] = enemy == p.target;
        if (!enemy->is_add() && p.sim->fixed_time && p.sim->vary_combat_length == 0)
            m[k + 1] = unit(std::floor(enemy->health_percentage() / 10. + .5), 10);
        m[k + 2] = enemy->is_add();
        if (enemy->arise_time >= timespan_t::zero())
            m[k + 3] = unit((now - enemy->arise_time).total_seconds(), 60.);
        adds += enemy->is_add();
    }
    totals[frames]++;
    totals[target_frames] += n;
    totals[add_frames] += adds;
    totals[max_targets] = std::max(totals[max_targets], double(n));
    totals[casts] += p.executing != nullptr;
    totals[channels] += p.channeling != nullptr;
    m[80] = unit(n, 8);
    m[81] = unit(adds, 8);
    m[82] = unit((p.gcd_ready - now).total_seconds(), 2.);
    m[83] = p.is_moving();
    if (p.executing && p.executing->execute_event)
        m[84] = unit(p.executing->execute_event->remains().total_seconds(), 6.);
    if (p.channeling && p.channeling->target) {
        const auto& entries = p.channeling->target_specific_dot.get_entries();
        const auto target = p.channeling->target->actor_index;
        const auto* d = target < entries.size() ? entries[target] : nullptr;
        if (d && d->is_ticking()) {
            m[85] = left(d, 8.);
            if (d->tick_event)
                m[86] = unit(d->time_to_next_tick().total_seconds(), 4.);
            m[87] = unit(d->current_tick, 16);
        }
    }
    switch (p.specialization()) {
#ifndef RELAY_MECHANISM_SUB
    case ROGUE_ASSASSINATION: mechanics::rogue(p, m, *this); break;
    case DEATH_KNIGHT_FROST:
    case DEATH_KNIGHT_UNHOLY: mechanics::death_knight(p, m, *this); break;
    case SHAMAN_ENHANCEMENT: mechanics::shaman(p, m, *this); break;
#endif
    default: shared(p, skills, buffs, dots, m, *this); break;
    }
}

void Mechanism::commit() {
    previous = totals;
}

void Mechanism::finish(player_t& p, int iteration) {
    using namespace mechanics;
    restore_frame_counts(*this);
    if (p.specialization() == DEATH_KNIGHT_FROST || p.specialization() == DEATH_KNIGHT_UNHOLY) {
        totals[runic_power_overflow] = p.iteration_resource_overflowed[RESOURCE_RUNIC_POWER];
        totals[runic_power_spent] = p.iteration_resource_lost[RESOURCE_RUNIC_POWER];
    }
    // One worker process has a fresh output directory for a single batch.
    static thread_local auto* file = std::fopen("mechanism.bin", "wbx");
    if (!file || std::fwrite(&iteration, sizeof(iteration), 1, file) != 1 ||
        std::fwrite(totals.data(), sizeof(double), totals.size(), file) != totals.size() || std::fflush(file))
        throw std::runtime_error("mechanism counters write failure");
    owner = nullptr;
    counters = nullptr;
}
} // namespace v2
