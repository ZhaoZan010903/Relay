// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Replay one training observation block. Inputs contain no action targets.
#include "evolution/second/inference/policy.hpp"
#include <filesystem>
#include <iostream>

namespace {
using I = std::uint32_t;

void ensure(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Reader {
    std::ifstream input;
    explicit Reader(const std::filesystem::path& path) : input(path, std::ios::binary) {}

    template <class T> void read(T* dst, I n = 1) {
        ensure(bool(input.read(reinterpret_cast<char*>(dst), n * sizeof(T))), "short example");
    }
};

template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("malformed observation accepted");
}

void run(const std::filesystem::path& weights, const std::filesystem::path& frames,
         const std::filesystem::path& names) {
    Reader reader(frames);
    char magic[8];
    reader.read(magic, 8);
    const bool modern = !std::memcmp(magic, "RLYFRM03", 8);
    if (!modern)
        reader.input.seekg(0);
    I header[5], rows;
    reader.read(header, 5);
    const auto [configs, n, m, d, tag] = header;
    reader.read(&rows);
    ensure(configs == 1 && n > 0 && n <= 512 && m > 1 && m <= 64 && d == 656 && rows && rows <= 16,
           "invalid example dimensions");
    std::vector<float> cfg(d), x(n);
    reader.read(cfg.data(), d);
    const std::string prior = (weights / "v1.rly").string();
    const std::string residual = (weights / "v2.head").string();
    const relay::apl::Policy policy(prior, residual, cfg, tag);
    ensure(n == policy.width() && m == policy.actions(), "schema mismatch");
    std::ifstream dict(names);
    std::vector<std::string> action(m);
    for (auto& entry : action)
        ensure(bool(std::getline(dict, entry)) && !entry.empty(), "invalid action text");
    rejects([&] { const relay::apl::Policy wrong(prior, residual, cfg, tag ^ 1); });
    for (I i = 0; i < rows; ++i) {
        std::uint64_t mask{};
        std::array<float, 256> z{};
        std::array<float, 96> history{};
        std::array<float, 128> detail{};
        std::array<std::uint8_t, 64> slots{};
        std::int32_t current = -1;
        reader.read(&mask);
        reader.read(x.data(), n);
        reader.read(z.data(), 256);
        reader.read(history.data(), 96);
        if (modern) {
            reader.read(detail.data(), 128);
            reader.read(slots.data(), 64);
            reader.read(&current);
        }
        const auto choose = [&] { return policy.choose(x, z, history, mask, detail, slots, current); };
        const auto choice = modern ? choose() : policy.choose(x, z, history, mask);
        ensure(choice.action < m && ((mask >> choice.action) & 1), "action outside mask");
        const auto options = slots[choice.action];
        ensure(options ? choice.cast >= 0 && choice.cast < 8 && (options & (1u << choice.cast))
                       : choice.cast == -1,
               "target outside mask");
        for (I j = 0; j < m; j++) {
            for (I t = 0; t < 8; ++t) {
                if (!(slots[j] & (1u << t)))
                    ensure(choice.target_logits[8 * j + t] == -1e9f, "unmasked invalid target");
                else if (j == choice.action)
                    ensure(choice.target_logits[8 * j + choice.cast] >= choice.target_logits[8 * j + t],
                           "non-greedy target");
            }
            if (!(mask & (1ull << j))) {
                ensure(choice.logits[j] == -1e9f, "masked action with non-sentinel score");
                continue;
            }
            ensure(choice.logits[choice.action] >= choice.logits[j], "non-greedy action");
            std::array<std::uint8_t, 64> single{};
            single[j] = slots[j];
            const auto forced = policy.choose(x, z, history, 1ull << j, detail, single, current);
            ensure(forced.action == j, "singleton mask");
            for (auto bits = single[j]; bits; bits &= bits - 1) {
                const int t = std::countr_zero(bits);
                single[j] = 1u << t;
                ensure(policy.choose(x, z, history, 1ull << j, detail, single, current).cast == t,
                       "singleton target");
            }
        }
        std::cout << frames.stem().string() << '\t' << i << '\t' << choice.action << '\t'
                  << action[choice.action] << '\t' << std::popcount(mask);
        if (modern)
            std::cout << '\t' << choice.cast;
        std::cout << '\n';
        rejects([&] { (void)policy.choose(x, z, history, 0, detail, slots, current); });
        if (m < 64)
            rejects([&] { (void)policy.choose(x, z, history, 1ull << m, detail, slots, current); });
        rejects([&] {
            (void)policy.choose(std::span(x).first(n - 1), z, history, mask, detail, slots, current);
        });
        rejects([&] {
            (void)policy.choose(x, z, std::span(history).first(95), mask, detail, slots, current);
        });
        rejects([&] { (void)policy.choose(x, z, history, mask, detail, slots, 8); });
        rejects([&] {
            (void)policy.choose(x, z, history, mask, std::span(detail).first(127), slots, current);
        });
        slots[0] = 1;
        rejects(choose);
        slots[0] = 0;
        history[7] = 2;
        rejects(choose);
        history[7] = 0;
        detail[0] = std::numeric_limits<float>::infinity();
        rejects(choose);
        detail[0] = 0;
        z[0] = std::numeric_limits<float>::quiet_NaN();
        rejects(choose);
    }
    ensure(reader.input.peek() == std::char_traits<char>::eof(), "long example");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) {
        std::cerr << "Usage: relay_demo WEIGHT_DIRECTORY EXAMPLE.frame ACTIONS.txt\n";
        return 2;
    }
    run(argv[1], argv[2], argv[3]);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
