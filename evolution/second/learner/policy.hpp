// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// One frozen residual, paired with the original RLYACT01 simulator actor.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace gen2 {
class Head {
    using U = std::uint32_t;
    std::array<U, 6> desc{};
    std::vector<float> params;
    std::array<float, 24> fixed{};
    enum : U { history = 1, mechanics = 2, config = 4, limited = 8, directed = 16 };
    bool joint = false;
    static void require(bool ok) {
        if (!ok)
            throw std::runtime_error("invalid Relay residual or observation");
    }
    static U checksum(U crc, std::span<const std::byte> bytes) {
        static constexpr auto table = [] {
            std::array<U, 256> t{};
            for (U i = 0; i < 256; i++) {
                U c = i;
                for (int k = 0; k < 8; k++)
                    c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
                t[i] = c;
            }
            return t;
        }();
        for (auto b : bytes)
            crc = table[(crc ^ std::to_integer<unsigned char>(b)) & 255] ^ (crc >> 8);
        return crc;
    }
    template <unsigned Width, bool Activate = true>
    static void relu(const float*& w, const float* x, unsigned n, float* dst) {
        // Compile-time widths vectorize across outputs, preserving input accumulation order.
        std::array<float, Width> y;
        std::copy_n(w, Width, y.data());
        w += Width;
        for (unsigned i = 0; i < n; i++, w += Width) {
            if (x[i] == 0.f)
                continue;
            for (unsigned j = 0; j < Width; j++)
                y[j] += x[i] * w[j];
        }
        for (unsigned j = 0; j < Width; j++)
            dst[j] = Activate ? std::max(y[j], 0.f) : y[j];
    }
    static void project(const float*& w, const float* x, unsigned m, float* y) {
        std::copy_n(w, m, y);
        w += m;
        for (unsigned i = 0; i < 48; i++, w += m) {
            if (x[i] == 0.f)
                continue;
            for (unsigned j = 0; j < m; j++)
                y[j] += x[i] * w[j];
        }
    }

  public:
    U schema_id() const { return desc[3]; }
    U base_crc() const { return desc[5]; }
    bool student() const { return desc[4] & limited; }
    bool targets() const { return desc[4] & directed; }
    bool extended() const { return joint; }

    Head(const char* path, std::span<const float> cfg) {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
        std::ifstream input(path, std::ios::binary);
        char magic[8];
        require(input.read(magic, 8) && input.read(reinterpret_cast<char*>(desc.data()), sizeof desc));
        joint = !std::memcmp(magic, "RLYV3R01", 8);
        require(joint || !std::memcmp(magic, "RLYV2R02", 8));
        const auto [n, m, d, tag, flags, crc] = desc;
        require(n > 0 && n <= 512 && m > 0 && m <= 64 && d > 0 && d <= 2048 && d == cfg.size() &&
                flags < (joint ? 32u : 16u));
        const U first = 3 * n + 256 + 7 + 4 * m + (n + 1) * 32 + (2 * m + 1) * 16;
        params.resize(first + (d + 1) * 24 + 257 * 24 + 133 * 16 + 113 * 64 + 65 * 48 + 49 * 4 +
                      49 * (m + 1) + (joint ? 129 * 48 + 49 * 24 + 25 * m : 0));
        U expected;
        require(input.read(reinterpret_cast<char*>(params.data()), params.size() * 4) &&
                input.read(reinterpret_cast<char*>(&expected), 4) &&
                input.peek() == std::char_traits<char>::eof());
        require(~checksum(checksum(~0u, std::as_bytes(std::span(desc))),
                          std::as_bytes(std::span(params))) == expected);
        for (auto v : params)
            require(std::isfinite(v));
        if (joint)
            for (unsigned i = 0; i < m; ++i) {
                float v = params[params.size() - m + i];
                require(v == 0.f || v == 1.f);
            }
        for (auto v : cfg)
            require(std::isfinite(v));
        const float* w = params.data() + first;
        // The static projection remains constant for this configuration, including after CF forks.
        relu<24>(w, cfg.data(), (flags & config) ? d : 0, fixed.data());
    }

    // Called after sensor delay and BEFORE stochastic corruption, prior inference
    // and history. No exact encounter duration or scheduled end enters this estimate.
    void restrict_observation(std::span<float> x, std::span<float> z, float time_bias,
                              float health_bias) const {
        if (!student())
            return;
        const unsigned n = desc[0];
        require(n == x.size() && n >= 2 && z.size() == 256 && std::abs(time_bias) <= 1 &&
                std::abs(health_bias) <= 1);
        const float* mode = params.data() + 2 * n;
        float hp = -1.f;
        for (unsigned i = 0; i < n; i++) {
            if (mode[i] == -1)
                x[i] = 0;
            if (mode[i] == -2) {
                if (!i || x[i - 1] <= 0) {
                    x[i] = 0;
                    continue;
                }
                const float bin = std::clamp(std::floor(x[i] / 5.f + .5f) * 5.f, 0.f, 100.f);
                if (hp < 0)
                    hp = bin;
                x[i] = std::clamp(bin + health_bias * 100.f, 0.f, 100.f);
            }
        }
        float left = std::max(5.f, 180.f - x[0]);
        if (x[0] >= 5 && hp >= 0 && hp < 100)
            left = std::clamp(x[0] * hp / (100.f - hp), 1.f, 360.f);
        x[1] = std::min(600.f, left * (1.f + time_bias));
        for (unsigned i = 2; i < n; i++)
            if (mode[i] > 0)
                x[i] = x[1] <= mode[i];
        std::fill(z.begin() + 8, z.begin() + 12, 0.f);
        std::fill(z.begin() + 13, z.begin() + 64, 0.f);
        for (unsigned i = 67; i < 192; i += 4)
            z[i] = 0.f;
        std::fill(z.begin() + 192, z.end(), 0.f);
    }

    // Select the current enemy on a tie, otherwise the lowest legal slot.
    // No destination is encoded as -1, separate from the real slot zero.
    static int preferred(std::uint8_t slots, int current) {
        if (current >= 0 && current < 8 && (slots & (1u << current)))
            return current;
        return slots ? std::countr_zero(slots) : -1;
    }

    float apply(std::span<const float> x, std::span<const float> z, std::uint64_t mask,
                std::span<float> scores, std::span<const float> hist, std::span<const float> detail,
                std::span<const std::uint8_t> slots, int current, std::span<float> target_scores) const {
        const auto [n, m, d, tag, flags, crc] = desc;
        require(x.size() == n && z.size() == 256 && scores.size() >= m && hist.size() == 96 && mask &&
                (m == 64 || !(mask >> m)) && detail.size() == 128 && current >= -1 && current < 8 &&
                (slots.size() == m || slots.size() == 64) && !slots[0] &&
                (target_scores.size() == 8 * m || target_scores.size() == 64 * 8));
        for (float v : detail)
            require(v >= 0.f && v <= 1.f);
        for (unsigned i = 0; i < slots.size(); ++i)
            require(!slots[i] || (mask & (1ull << i)));
        const float* w = params.data();
        float tmp[512], fused[112];
        for (unsigned i = 0; i < n; i++)
            tmp[i] = std::clamp((x[i] - w[i]) * w[n + i], -8.f, 8.f);
        const auto* z_inv = w + 3 * n;
        const auto* h_inv = z_inv + 256;
        const auto* tokens = h_inv + 7;
        w = tokens + 4 * m;
        relu<32>(w, tmp, n, fused);
        float best = scores[std::countr_zero(mask)];
        for (auto bits = mask; bits; bits &= bits - 1)
            best = std::max(best, scores[std::countr_zero(bits)]);
        for (unsigned i = 0; i < m; i++) {
            const bool legal = mask & (1ull << i);
            tmp[i] = float(legal);
            tmp[m + i] = legal ? std::clamp(scores[i] - best, -16.f, 0.f) * .125f : 0.f;
        }
        relu<16>(w, tmp, 2 * m, fused + 32);
        std::copy(fixed.begin(), fixed.end(), fused + 48);
        w += 24 * (d + 1);
        float extra[256]{};
        if (flags & mechanics)
            for (unsigned i = 0; i < 256; i++)
                extra[i] = std::clamp(z[i] * z_inv[i], -4.f, 4.f);
        relu<24>(w, extra, 256, fused + 72);
        std::fill_n(tmp, 132, 0.f);
        if (flags & history) {
            for (unsigned i = 0; i < 12; i++) {
                const auto* h = hist.data() + 8 * i;
                require(h[0] >= 0 && h[0] < m && h[0] == std::floor(h[0]) && (h[7] == 0 || h[7] == 1));
                for (unsigned j = 0; j < 4; j++)
                    tmp[i * 11 + j] = tokens[4 * unsigned(h[0]) + j] * h[7];
                for (unsigned j = 0; j < 7; j++)
                    tmp[i * 11 + 4 + j] = std::clamp(h[j + 1] * h_inv[j], -4.f, 4.f);
            }
        }
        relu<16>(w, tmp, 132, fused + 96);
        float a[64], b[48], query[4], out[65];
        relu<64>(w, fused, 112, a);
        relu<48, false>(w, a, 64, b);
        const float* extra_w = w + 49 * (4 + m + 1);
        if (joint && (flags & mechanics)) {
            float addition[48];
            relu<48, false>(extra_w, detail.data(), 128, addition);
            for (unsigned i = 0; i < 48; ++i)
                b[i] += addition[i];
        } else if (joint) {
            extra_w += 129 * 48;
        }
        for (float& v : b)
            v = std::max(v, 0.f);
        project(w, b, 4, query);
        project(w, b, m + 1, out);
        for (unsigned i = 0; i < m; i++) {
            if (!(mask & (1ull << i))) {
                scores[i] = -1e9f;
                continue;
            }
            float skill = 0;
            if (i < 32)
                for (unsigned j = 0; j < 4; j++)
                    skill += query[j] * extra[64 + i * 4 + j];
            scores[i] += 4 * (out[i] + skill);
            require(std::isfinite(scores[i]));
        }
        require(std::isfinite(out[m]));
        std::fill(target_scores.begin(), target_scores.end(), -1e9f);
        float context[24]{};
        if (targets())
            relu<24, false>(extra_w, b, 48, context);
        for (unsigned i = 1; i < m; ++i) {
            const auto options = slots[i];
            if (!options)
                continue;
            if (!targets() || !extra_w[24 * m + i] || std::has_single_bit(options)) {
                target_scores[8 * i + preferred(options, current)] = 0.f;
                continue;
            }
            // A conditional distribution per skill. Slot features have no
            // learned positional IDs, so the same weights also work on adds.
            for (auto bits = options; bits; bits &= bits - 1) {
                const int t = std::countr_zero(bits);
                float local[24]{};
                local[0] = float(t == current);
                if (flags & mechanics) {
                    std::copy_n(&detail[10 * t + 1], 9, local + 1);
                    std::copy_n(extra + 192 + t * 8, 8, local + 10);
                    for (unsigned j = 0; j < 6; ++j)
                        local[18 + j] = float(local[4 + j] > 0.f);
                }
                float logit = 2.f * local[0];
                for (unsigned j = 0; j < 24; ++j)
                    logit += (context[j] + 8.f * extra_w[24 * i + j]) * local[j];
                require(std::isfinite(logit));
                target_scores[8 * i + t] = logit;
            }
        }
        return out[m];
    }

    // Preserve source compatibility for legacy replay harnesses.
    float apply(std::span<const float> x, std::span<const float> z, std::uint64_t mask,
                std::span<float> scores, std::span<const float> hist) const {
        require(!joint);
        std::array<float, 512> unused;
        return apply(x, z, mask, scores, hist, std::array<float, 128>{}, std::array<std::uint8_t, 64>{},
                     -1, unused);
    }
};
} // namespace gen2
