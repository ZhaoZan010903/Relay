// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Only used by the isolated Linux training binaries. No network or game I/O.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <span>
#include <stdexcept>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace arena {
struct recorder {
    FILE *file = nullptr;
    int tx = -1, iteration = -1, slot = 0;
    const char *kind = std::getenv("RELAY_ARENA");
    bool branch = kind && std::string_view(kind) == "cf";
    double next = 0;
    std::mt19937_64 gen;
    static constexpr int samples = 4;
    recorder() {
        if (!kind) return;
        if (branch && std::distance(std::filesystem::directory_iterator("/proc/self/task"),
                                    std::filesystem::directory_iterator()) != 1)
            throw std::runtime_error("counterfactual requires a single-threaded worker");
        file = std::fopen("steps.bin", "wbx");
        if (!file) throw std::runtime_error("cannot open decision file");
        gen.seed(std::stoull(std::getenv("RELAY_PAIR_BASE")) ^ 0x4ce531b8ull);
    }
    ~recorder() { if (file && tx < 0 && std::fclose(file)) ::_exit(87); }
    void save(int i, std::span<const float> x, std::uint64_t mask, int a, int b, float lp, double dps) {
        // packed scalar layout: <iQii fd plus N float32 observations
        const auto write = [this](auto* p, size_t n = 1) {
            if (std::fwrite(p, sizeof(*p), n, file) != n) throw std::runtime_error("decision log");
        };
        write(&i); write(&mask); write(&a); write(&b); write(&lp); write(&dps); write(x.data(), x.size());
    }
    void trace(int i, std::span<const float> x, std::uint64_t mask, int a, float lp) {
        if (file && !branch && tx < 0 && !std::has_single_bit(mask)) save(i,x,mask,a,a,lp,0);
    }
    void finish(double duration, double damage) {
        if (tx >= 0) {
            const double dps = damage / duration;
            const auto n = ::write(tx, &dps, sizeof(dps));
            ::close(tx);
            ::_exit(n == sizeof(dps) ? 0 : 85);
        }
        if (file && std::fflush(file)) throw std::runtime_error("short decision file");
    }
    template<class Policy>
    int branch_at(int i, std::span<const float> x, std::uint64_t mask, int chosen,
                  double seconds, const Policy &policy) {
        if (!branch || tx >= 0 || chosen < 0) return chosen;
        const auto timepoint = [&] {
            return (slot + std::generate_canonical<double,53>(gen)*0.86) * seconds / samples;
        };
        if (iteration != i) { iteration = i; slot = 0; next = timepoint(); }
        if (slot >= samples || x.front() < next || chosen == 0) return chosen;
        auto available = mask & ~(std::uint64_t{1} << chosen) & ~std::uint64_t{1};
        if (!available) return chosen;
        while (slot+1 < samples && x.front() >= (slot+1) * seconds / samples) {
            ++slot; next = timepoint();
        }
        if (x.front() < next) return chosen;
        ++slot; next = timepoint();
        std::array<float,64> scores{};
        if (!policy.logits(x,scores)) throw std::runtime_error("invalid behaviour logits");
        int alt = std::countr_zero(available);
        const bool explore = (gen() & 3) == 0;
        unsigned seen = 0;
        for (; available; available &= available-1) {
            const int a = std::countr_zero(available);
            if (explore ? gen()%++seen == 0 : scores[a] > scores[alt]) alt = a;
        }
        // Clone AFTER computing the action, before resolving it. The control
        // child takes the same action. Neither child advances the parent's RNG.
        const auto parent = ::getpid();
        for (int choice : {chosen, alt}) {
            int fd[2];
            if (::pipe(fd)) throw std::runtime_error("continuation pipe");
            const pid_t pid = ::fork();
            if (!pid) {
                ::close(fd[0]); tx = fd[1];
                if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || ::getppid()!=parent) ::_exit(89);
                return choice;
            }
            if (pid < 0) throw std::runtime_error("continuation fork");
            ::close(fd[1]);
            int status = 0; pid_t done;
            do { done = ::waitpid(pid,&status,0); } while (done < 0 && errno == EINTR);
            double score = 0;
            const auto n = ::read(fd[0], &score, sizeof(score));
            ::close(fd[0]);
            if (done != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0 ||
                n != sizeof(score) || !std::isfinite(score))
                throw std::runtime_error("invalid continuation");
            save(i,x,mask,chosen,choice,0,score);
        }
        return chosen;
    }
};
inline recorder& log() { static thread_local recorder s; return s; }
} // namespace arena
