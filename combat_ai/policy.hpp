#pragma once

// Frozen actor for offline SimulationCraft runs. No training or game I/O dependencies.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FMA__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace combat_ai {
class Policy {
    static constexpr unsigned max_width = 256;
    static constexpr unsigned max_actions = 64;
    std::array<std::uint32_t, 6> dims_{};
    std::vector<float> weights_;

    static std::uint32_t checksum(std::uint32_t crc, std::span<const std::byte> bytes) {
        for (std::byte byte : bytes) {
            crc ^= std::to_integer<unsigned char>(byte);
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
        return crc;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FMA__)
    // Keep all hidden accumulators in registers on AVX2 CPUs. Each lane still sums in input order.
    template <unsigned Width>
    __attribute__((target("avx2,no-fma"))) static const float* hidden_avx(const float* w, const float* x,
                                                                          float* y, unsigned n) {
        __m256 sum[Width / 8];
#pragma GCC unroll 12
        for (unsigned k = 0; k < Width / 8; ++k)
            sum[k] = _mm256_loadu_ps(w + 8 * k);
        w += Width;
        for (unsigned i = 0; i < n; ++i, w += Width) {
            if (x[i] == 0.0f)
                continue;
            const auto value = _mm256_set1_ps(x[i]);
#pragma GCC unroll 12
            for (unsigned k = 0; k < Width / 8; ++k)
                sum[k] = _mm256_add_ps(sum[k], _mm256_mul_ps(value, _mm256_loadu_ps(w + 8 * k)));
        }
#pragma GCC unroll 12
        for (unsigned k = 0; k < Width / 8; ++k)
            _mm256_storeu_ps(y + 8 * k, _mm256_max_ps(_mm256_setzero_ps(), sum[k]));
        return w;
    }
#endif

    // Input-major matrices allow contiguous SIMD adds. No allocations in the decision path.
    static const float* affine(const float* w, const float* x, float* y, unsigned n, unsigned m,
                               bool relu) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FMA__)
        if (relu && __builtin_cpu_supports("avx2")) {
            if (m == 96)
                return hidden_avx<96>(w, x, y, n);
            if (m == 64)
                return hidden_avx<64>(w, x, y, n);
            if (m == 32)
                return hidden_avx<32>(w, x, y, n);
        }
#endif
        std::copy_n(w, m, y);
        w += m;
        for (unsigned i = 0; i < n; ++i, w += m) {
            if (x[i] == 0.0f)
                continue;
            unsigned j = 0;
#if defined(__SSE2__)
            // Vectorize across outputs, preserving each dot product's accumulation order.
            const auto value = _mm_set1_ps(x[i]);
            for (; j + 4 <= m; j += 4) {
                const auto product = _mm_mul_ps(value, _mm_loadu_ps(w + j));
                _mm_storeu_ps(y + j, _mm_add_ps(_mm_loadu_ps(y + j), product));
            }
#endif
            for (; j < m; ++j)
                y[j] += x[i] * w[j];
        }
        if (relu)
            for (unsigned j = 0; j < m; ++j)
                y[j] = std::max(y[j], 0.0f);
        return w;
    }

  public:
    int num_features() const { return static_cast<int>(dims_[0]); }
    int num_actions() const { return static_cast<int>(dims_[3]); }
    std::uint32_t schema_id() const { return dims_[4]; }
    bool mixed() const { return dims_[5] == 1; }

    bool load(const std::string& path, std::string& error) {
        static_assert(std::endian::native == std::endian::little);
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        error.clear();
        auto fail = [&](const char* message) {
            error = message;
            return false;
        };
        std::ifstream input(path, std::ios::binary);
        if (!input)
            return fail("cannot open actor");
        char magic[8]{};
        std::array<std::uint32_t, 6> header{};
        if (!input.read(magic, 8) || !std::equal(magic, magic + 8, "RLYACT01") ||
            !input.read(reinterpret_cast<char*>(header.data()), sizeof(header)))
            return fail("invalid actor header");
        const auto [n, a, b, m, schema, mode] = header;
        if (!n || n > 512 || !a || a > max_width || !b || b > max_width || !m || m > max_actions ||
            mode > 1)
            return fail("invalid actor dimensions or mode");
        std::vector<float> data(2 * n + (n + 1) * a + (a + 1) * b + (b + 1) * m);
        std::uint32_t expected = 0;
        if (!input.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float)) ||
            !input.read(reinterpret_cast<char*>(&expected), sizeof(expected)) ||
            input.peek() != std::char_traits<char>::eof())
            return fail("invalid actor size");
        auto crc = checksum(~0u, std::as_bytes(std::span(header)));
        if (~checksum(crc, std::as_bytes(std::span(data))) != expected)
            return fail("actor checksum mismatch");
        if (!std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }))
            return fail("nonfinite actor parameter");
        dims_ = header;
        weights_.swap(data);
        return true;
    }

    bool logits(std::span<const float> x, std::span<float> out) const {
        const auto [n, a, b, m, schema, mode] = dims_;
        if (!n || x.size() != n || out.size() < m)
            return false;
        std::array<float, 512> scaled;
        std::array<float, max_width> first, second;
        const auto* w = weights_.data();
        for (unsigned i = 0; i < n; ++i) {
            if (!std::isfinite(x[i]))
                return false;
            scaled[i] = std::clamp((x[i] - w[i]) * w[n + i], -8.0f, 8.0f);
        }
        w = affine(w + 2 * n, scaled.data(), first.data(), n, a, true);
        w = affine(w, first.data(), second.data(), a, b, true);
        affine(w, second.data(), out.data(), b, m, false);
        return std::all_of(out.begin(), out.begin() + m, [](float s) { return std::isfinite(s); });
    }

    // uniform is drawn independently from the simulator RNG. Greedy ties go to the lower action id.
    // The returned log probability is for this exact sampling distribution, including the legal mask.
    int choose(std::span<const float> x, std::uint64_t legal, float temperature = 0, double uniform = 0,
               float* logp = nullptr) const {
        std::array<float, max_actions> scores;
        const int m = num_actions();
        if (!legal || (m < 64 && (legal >> m)) || !std::isfinite(temperature) || temperature < 0 ||
            !(uniform >= 0 && uniform < 1) || !logits(x, scores))
            return -1;
        int best = std::countr_zero(legal);
        for (int i = best + 1; i < m; ++i)
            if ((legal & (1ull << i)) && scores[i] > scores[best])
                best = i;
        if (temperature == 0) {
            if (logp)
                *logp = 0;
            return best;
        }
        std::array<double, max_actions> mass{};
        double total = 0;
        for (int i = 0; i < m; ++i)
            if (legal & (1ull << i)) {
                mass[i] = std::exp((double(scores[i]) - scores[best]) / temperature);
                total += mass[i];
            }
        double threshold = uniform * total;
        double sum = 0;
        int chosen = best;
        for (int i = 0; i < m; ++i) {
            sum += mass[i];
            if (mass[i] > 0) {
                chosen = i;
                if (sum > threshold)
                    break;
            }
        }
        if (logp)
            *logp = static_cast<float>(std::log(mass[chosen] / total));
        return chosen;
    }
};
} // namespace combat_ai
