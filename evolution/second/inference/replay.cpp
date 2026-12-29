// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Validate and time in-memory decisions, without creating a combat simulation.
#include "policy.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
template <class T> void read(T* ptr, size_t n = 1) {
    if (!std::cin.read(reinterpret_cast<char*>(ptr), sizeof(T) * n))
        throw std::runtime_error("short observation");
}
template <class T> void write(const T* ptr, size_t n = 1) {
    if (!std::cout.write(reinterpret_cast<const char*>(ptr), sizeof(T) * n))
        throw std::runtime_error("short write");
}
struct Frame {
    std::uint64_t mask{};
    std::array<float, 512> state{};
    std::array<float, 256> mechanics{};
    std::array<float, 96> history{};
    std::array<float, 128> detail{};
    std::array<std::uint8_t, 64> slots{};
    std::int32_t current = -1;
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        return 1;
    char magic[8];
    read(magic, 8);
    if (std::memcmp(magic, "RLYFRM03", 8))
        return 2;
    std::uint32_t desc[5];
    read(desc, 5);
    const auto [kits, width, actions, cfg_size, schema] = desc;
    if (!kits || kits > 4096 || width > 512 || !width || !actions || actions > 64 || !cfg_size ||
        cfg_size > 2048)
        return 2;
    using Clock = std::chrono::steady_clock;
    std::vector<float> config(cfg_size);
    for (unsigned i = 0; i < kits; i++) {
        std::uint32_t n{};
        read(&n);
        read(config.data(), config.size());
        const relay::apl::Policy model(argv[1], argv[2], config, schema);
        if (!n || n > 100000 || model.actions() != actions || model.width() != width)
            return 3;
        std::vector<Frame> frames(n);
        for (auto& r : frames) {
            read(&r.mask);
            read(r.state.data(), width);
            read(r.mechanics.data(), 256);
            read(r.history.data(), 96);
            read(r.detail.data(), 128);
            read(r.slots.data(), 64);
            read(&r.current);
        }
        const auto infer = [&](const Frame& r) {
            return model.choose(std::span(r.state).first(width), r.mechanics, r.history, r.mask, r.detail,
                                r.slots, r.current);
        };
        for (unsigned j = 0; j < 8; j++) {
            const auto sample = infer(frames[j % n]);
            if (!(frames[j % n].mask & (1ull << sample.action)))
                return 4;
        }
        for (const auto& r : frames) {
            const auto before = Clock::now();
            const auto q = infer(r);
            const auto after = Clock::now();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(after - before).count();
            if (!(r.mask & (1ull << q.action)) || ns < 0)
                return 5;
            write(&q.action);
            write(&q.value);
            write(q.logits.data(), actions);
            write(&ns);
            write(&q.cast);
            write(q.target_logits.data(), 8 * actions);
        }
    }
    if (std::cin.peek() != std::char_traits<char>::eof())
        return 6;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 7;
}
