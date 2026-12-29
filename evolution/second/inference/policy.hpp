// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// C++20 standalone greedy inference for a single frozen Relay policy.
// Files are verified, unpacked components of the same .relay container.
#pragma once
#ifdef RELAY_SIMC_NATIVE_PRIOR
#include <policy.hpp> // compile against the pinned simulator's staged prior
#else
#include "../../../combat_ai/policy.hpp"
#endif
#include "../learner/policy.hpp"
#include <string_view>

namespace relay::apl {
struct Decision {
    std::array<float, 64> logits{};
    float value{};
    std::uint32_t action{};
    std::int32_t cast = -1;
    std::array<float, 64 * 8> target_logits;
};

class Policy {
    using I = std::uint32_t;
    combat_ai::Policy base_;
    gen2::Head delta_;
    static void verify(bool ok) {
        if (!ok)
            throw std::invalid_argument("incompatible Relay policy or observation");
    }
    static bool finite(std::span<const float> x) {
        return std::all_of(x.begin(), x.end(), [](float a) { return std::isfinite(a); });
    }

  public:
    Policy(const std::string& base, const std::string& delta, std::span<const float> config, I schema)
        : delta_(delta.c_str(), config) {
        std::string message;
        if (!base_.load(base, message))
            throw std::runtime_error(message);
        std::ifstream v1(base, std::ios::binary), v2(delta, std::ios::binary);
        I crc{}, fields[6]{};
        verify(bool(v1.seekg(-4, std::ios::end).read(reinterpret_cast<char*>(&crc), sizeof crc)));
        verify(bool(v2.seekg(8).read(reinterpret_cast<char*>(fields), sizeof fields)));
        verify(!base_.mixed() && crc == delta_.base_crc() && schema == base_.schema_id() &&
               schema == delta_.schema_id() && (fields[4] == 7 || fields[4] == 23) &&
               fields[0] == width() && fields[1] == actions() && config.size() == fields[2] &&
               finite(config));
    }
    I actions() const { return static_cast<I>(base_.num_actions()); }
    I width() const { return static_cast<I>(base_.num_features()); }

    // Use only legal actions, even if a score falls below the mask sentinel.
    // An empty mask is an invalid observation. Ties use the lowest action ID.
    [[nodiscard]] Decision choose(std::span<const float> x, std::span<const float> mechanisms,
                                  std::span<const float> history, std::uint64_t mask,
                                  std::span<const float> detail, std::span<const std::uint8_t> slots,
                                  int current) const {
        Decision out;
        verify(mask && (actions() == 64 || !(mask >> actions())) && finite(mechanisms) &&
               finite(history) && base_.logits(x, out.logits));
        out.value = delta_.apply(x, mechanisms, mask, std::span(out.logits).first(actions()), history,
                                 detail, slots, current, out.target_logits);
        out.action = std::countr_zero(mask);
        for (auto valid = mask & (mask - 1); valid; valid &= valid - 1) {
            const auto id = std::countr_zero(valid);
            if (out.logits[id] > out.logits[out.action])
                out.action = id;
        }
        auto options = slots[out.action];
        out.cast = gen2::Head::preferred(options, current);
        const auto* rank = out.target_logits.data() + 8 * out.action;
        for (auto bits = options; bits; bits &= bits - 1) {
            const auto t = std::countr_zero(bits);
            if (rank[t] > rank[out.cast])
                out.cast = t;
        }
        return out;
    }

    [[nodiscard]] Decision choose(std::span<const float> x, std::span<const float> mechanisms,
                                  std::span<const float> history, std::uint64_t mask) const {
        verify(!delta_.extended());
        return choose(x, mechanisms, history, mask, std::array<float, 128>{},
                      std::array<std::uint8_t, 64>{}, -1);
    }
};
} // namespace relay::apl
