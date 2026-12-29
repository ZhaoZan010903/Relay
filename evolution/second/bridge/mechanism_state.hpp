// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
#pragma once
#include "mechanism.hpp"
#include "simulationcraft.hpp"
#include <algorithm>
#include <cmath>

namespace v2::mechanics {
inline float unit(double raw, double limit = 1.) {
    return limit > 0 ? static_cast<float>(std::clamp(raw / limit, 0., 1.)) : 0.f;
}
inline float delta(const Mechanism& s, Counter key, double limit) {
    return unit(s.totals[key] - s.previous[key], limit);
}
inline float fraction(const buff_t* b) {
    return b && b->check() ? unit(b->check(), b->max_stack()) : 0;
}
inline float left(const buff_t* b, double limit = 20.) {
    return b && b->check() ? unit(b->remains().total_seconds(), limit) : 0;
}
inline float left(const dot_t* d, double limit = 20.) {
    return d && d->is_ticking() ? unit(d->remains().total_seconds(), limit) : 0;
}
inline float left(const cooldown_t* c, double limit = 20.) {
    return c && c->down() ? unit(c->remains().total_seconds(), limit) : 0;
}
inline float snapshot(const dot_t* d) {
    return d && d->is_ticking() && d->state ? unit(d->state->persistent_multiplier, 4.) : 0;
}
// The simple shared case uses the base spell duration. Do not evaluate action
// expressions, recalculate a snapshot, create a target or advance the event queue.
inline bool refresh(const dot_t* d, timespan_t duration = timespan_t::zero()) {
    if (!d || !d->is_ticking() || !d->current_action)
        return false;
    auto* a = d->current_action;
    switch (a->dot_behavior) {
    case dot_behavior_e::DOT_REFRESH_PANDEMIC:
        if (duration <= timespan_t::zero())
            duration = a->dot_duration.value();
        return duration > timespan_t::zero() && d->remains() <= duration * .3;
    case dot_behavior_e::DOT_REFRESH_DURATION:
        return d->tick_event && d->remains() <= d->time_to_next_full_tick();
    case dot_behavior_e::DOT_EXTEND:
    case dot_behavior_e::DOT_ROLLING:
        return true;
    default:
        return false;
    }
}
template <class Actor> const auto* existing(Actor& p, const player_t* target) {
    // target_specific_t::operator[] resizes its table even on const lookups.
    const auto& rows = p.target_data.get_entries();
    return target->actor_index < rows.size() ? rows[target->actor_index] : nullptr;
}
template <class F>
inline void trigger(const player_t* actor, const buff_t* b, Counter gains, Counter losses, F roll) {
    bool capped = b->at_max_stacks();
    if (roll()) {
        add(actor, gains);
        add(actor, losses, capped);
    }
}
template <class T, class F>
inline void duration_change(const player_t* actor, T* effect, Counter counter, F adjust) {
    auto before = effect->remains();
    adjust();
    auto diff = (effect->remains() - before).total_seconds();
    add(actor, counter, std::max(0., counter == hot_hand_extension ? diff : -diff));
}
} // namespace v2::mechanics
