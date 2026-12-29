// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Standalone offline parity harness. No simulation or combat file access.
#include "policy.hpp"
#include <iostream>

template <class T> void read(T* p, std::size_t count = 1) {
    if (!std::cin.read(reinterpret_cast<char*>(p), sizeof(T) * count))
        throw std::runtime_error("short parity sample");
}

int main(int argc, char** argv) try {
    if (argc != 2)
        return 1;
    std::uint32_t dims[4];
    read(dims, 4);
    const auto [count, n, m, d] = dims;
    if (!count || n > 512 || m > 64 || d > 2048)
        return 2;
    std::vector<float> config(d), x(n), z(256), hist(96), detail(128), scores(m + 1 + 8 * m);
    std::vector<std::uint8_t> slots(m);
    read(config.data(), d);
    gen2::Head model(argv[1], config);
    for (unsigned i = 0; i < count; i++) {
        std::uint64_t mask;
        std::int32_t current;
        read(&mask);
        read(x.data(), n);
        read(z.data(), 256);
        read(hist.data(), 96);
        read(scores.data(), m);
        read(detail.data(), 128);
        read(slots.data(), m);
        read(&current);
        scores[m] = model.apply(x, z, mask, std::span(scores).first(m), hist, detail, slots, current,
                                std::span(scores).subspan(m + 1));
        std::cout.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(float));
    }
    if (!std::cout || std::cin.peek() != std::char_traits<char>::eof())
        return 3;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 4;
}
