// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>
struct action_t;
struct player_t;
struct buff_t;
namespace v2 {
using Mask = std::uint64_t;
using Data = std::span<const float>;
using Flights = std::array<std::vector<const action_t*>, 64>;
using Resources = std::array<int, 3>;
template <class T> Resources resources(const T& list) {
    Resources out{};
    for (size_t i = 0; i < list.size() && i < 3; ++i)
        out[i] = list[i];
    return out;
}
struct Decision {
    int action, cast;
    constexpr Decision(int a = -1, int t = -1) : action(a), cast(t) {}
};
void begin(int iteration, double seconds, std::uint32_t schema, player_t&);
bool natural();
bool delayed();
bool target_policy();
bool prefix(player_t& p, bool observe);
bool needs_state(Mask mask);
void capture(player_t&, Data x, Mask, Resources, std::span<action_t* const>,
             std::span<const buff_t* const>, std::span<const std::string_view>, const Flights*,
             std::span<action_t* const> available, Mask secondary_only);
std::span<float> prior();
Data features();
Decision annotation(int id, const action_t* action);
int choose(int n, Mask mask, float temperature, double uniform, float& logp,
           const std::function<Decision()>& expert);
void aim(player_t&, action_t&, unsigned id);
void commit(player_t&, const action_t*, int chosen, Mask mask, float logp, bool teacher);
double raid_damage(const player_t&);
void finish(player_t&, Resources, double duration, double damage);
} // namespace v2
