// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
#pragma once
#include <array>
#include <span>
#include <string_view>

struct action_t;
struct buff_t;
struct player_t;

namespace v2 {
using MechanismFrame = std::array<float, 128>;
using MechanismTotals = std::array<double, 64>;

struct Mechanism {
    MechanismTotals totals{}, previous{};
    void reset(player_t&);
    void read(player_t&, std::span<action_t* const>, std::span<const buff_t* const>,
              std::span<const std::string_view>, MechanismFrame&, bool forced);
    void commit();
    void finish(player_t&, int iteration);
};

namespace mechanics {
// Counters are per controlled actor, per iteration. Other team members and pets
// can execute the same instrumented class methods, even in observe mode.
enum Counter : unsigned {
    frames, target_frames, add_frames, active_dots, refreshable_dots, channels, casts, max_targets,
    apply_poison, lethal, lethal_second, utility, utility_second, deadly_hits, deadly_instant,
    amplifying_hits, amplifying_spent, amplifying_overflow, paired_poison_frames, garrote_frames,
    rupture_frames, improved_garrote_frames, last_deadly_at, last_amplifying_at,
    km_procs, km_overflow, km_spent, rime_procs, rime_overflow, rime_spent, runes_filled,
    runes_granted, runes_overflow, runes_spent, rune_idle_frames, runic_power_overflow,
    pillar_frames, km_at_cap_frames, rime_at_cap_frames, runic_power_spent,
    mw_gained, mw_spent, mw_overflow, surge_procs, surge_overflow, surge_spent, strike_resets,
    strike_cdr, lash_cdr, hot_hand_frames, tempest_procs, tempest_spent, blast_spent, hot_hand_procs,
    doom_winds_frames, blast_procs, mw_at_cap_frames, tempest_overflow, blast_overflow,
    hot_hand_extension, first_deadly_at, first_amplifying_at, poison_instant_hits, poison_wound_hits,
    count
};
static_assert(count == MechanismTotals{}.size());

inline thread_local const player_t* owner = nullptr;
inline thread_local MechanismTotals* counters = nullptr;
inline void add(const player_t* actor, Counter key, double value = 1) {
    if (actor == owner && counters)
        (*counters)[key] += value;
}
inline void poison(const player_t* actor, Counter hits, double at) {
    if (actor != owner || !counters)
        return;
    bool deadly = hits == deadly_hits;
    if (!(*counters)[hits]++)
        (*counters)[deadly ? first_deadly_at : first_amplifying_at] = at;
    (*counters)[deadly ? last_deadly_at : last_amplifying_at] = at;
}
void rogue_setup(player_t&, Mechanism&);
void rogue(player_t&, MechanismFrame&, Mechanism&);
void death_knight(player_t&, MechanismFrame&, Mechanism&);
void shaman(player_t&, MechanismFrame&, Mechanism&);
} // namespace mechanics
} // namespace v2
