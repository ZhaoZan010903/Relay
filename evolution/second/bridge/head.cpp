// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
#include "../learner/policy.hpp"
#include "decision.hpp"
#include <optional>
namespace v2 {
static std::optional<gen2::Head> policy;
void init_head(std::uint32_t schema) {
    const auto* path = std::getenv("RELAY_HEAD");
    if (!path || policy)
        return;
    std::ifstream input(std::getenv("RELAY_STATIC"), std::ios::binary | std::ios::ate);
    const auto n = input.tellg();
    if (n <= 0 || n > 8192 || n % 4)
        throw std::runtime_error("invalid static shape");
    std::vector<float> cfg(n / 4);
    if (!input.seekg(0).read(reinterpret_cast<char*>(cfg.data()), n))
        throw std::runtime_error("short static");
    policy.emplace(path, cfg);
    std::ifstream base(std::getenv("RELAY_POLICY"), std::ios::binary);
    std::uint32_t crc{};
    if (!base.seekg(-4, std::ios::end).read(reinterpret_cast<char*>(&crc), 4) || policy->student() ||
        policy->base_crc() != crc || policy->schema_id() != schema)
        throw std::runtime_error("head / prior schema or checksum mismatch");
}
bool target_policy() {
    return policy && policy->targets();
}
float apply_head(Data x, Data z, Mask mask, std::span<float> scores, Data hist, Data m,
                 std::span<const std::uint8_t> slots, int current, std::span<float> logits) {
    if (policy)
        return policy->apply(x, z, mask, scores, hist, m, slots, current, logits);
    // The historical bare actor has no target head.
    std::fill(logits.begin(), logits.end(), -1e9f);
    for (unsigned i = 1; i < scores.size(); ++i)
        if (slots[i])
            logits[8 * i + gen2::Head::preferred(slots[i], current)] = 0;
    return 0;
}
} // namespace v2
