// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Common read-only DBC initialization. One child per independent invocation,
// including its full warm-up and all the original batch's iterations.
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;

void check(bool condition) {
    if (!condition)
        throw std::invalid_argument("invalid offline batch job");
}

template <class T> T number(const std::string& input) {
    T value{};
    const char* end = input.data() + input.size();
    auto parsed = std::from_chars(input.data(), end, value);
    check(parsed.ec == std::errc{} && parsed.ptr == end);
    return value;
}

void option(const char* key, const std::string& value) {
    if (setenv(key, value.c_str(), 1) != 0)
        _exit(73);
}

std::int64_t micros(timeval value) {
    return value.tv_sec * 1000000LL + value.tv_usec;
}

struct job_t {
    std::string out, mode, policy, seed, temperature, policy_seed, record;
    std::vector<std::string> args, fields;

    explicit job_t(const std::string& line) {
        check(line.size() <= 16384 && line.find('\r') == std::string::npos &&
              line.find('\0') == std::string::npos);

        std::size_t start = 0;
        for (;;) {
            const auto next = line.find('\t', start);
            fields.push_back(line.substr(start, next - start));
            if (next == std::string::npos)
                break;
            start = next + 1;
        }
        check(fields.size() >= 26 && (fields.size() - 26) % 3 == 0);
        out = fields[0];
        const auto& profile = fields[1];
        mode = fields[2];
        policy = fields[3];
        const auto& targets = fields[4];
        const auto& seconds = fields[5];
        const auto count = number<unsigned>(fields[6]);
        seed = fields[7];
        const auto& talents = fields[8];
        temperature = fields[9];
        policy_seed = fields[10];
        record = fields[11];
        const auto base = number<std::uint64_t>(seed);
        const float temp = number<float>(temperature);
        check(fs::path(out).is_absolute() && fs::path(profile).is_absolute() &&
              fs::path(profile).extension() == ".simc" && fs::is_regular_file(profile));
        check(mode == "off" || mode == "pure" || mode == "teacher");
        check(mode == "pure" ? (fs::path(policy).is_absolute() && fs::is_regular_file(policy))
                             : policy == "-" && temp == 0);
        check(std::isfinite(temp) && temp >= 0 && number<std::uint64_t>(policy_seed) > 0);
        check(targets == "1" || targets == "2" || targets == "3" || targets == "5" || targets == "8");
        const auto length = number<int>(seconds);
        check(length >= 60 && length <= 360);
        check(count > 0 && count <= 4096 && base >= 4000000 && base < (1ULL << 44) - count);
        if (record != "summary")
            check((base >= 30100000000ULL && base + count < 31000000000ULL) ||
                  (base >= 34000000000ULL && base + count < 59000000000ULL));
        if (record != "summary") {
            check(record == "dagger" || record == "learn" || record == "full_learn");
            check(mode == "pure" || (mode == "teacher" && (record == "learn" || record == "full_learn")));
        }
        for (auto i : {12, 13})
            if (fields[i] != "-")
                check(fs::path(fields[i]).is_absolute() && fs::is_regular_file(fields[i]));
        check(fields[12] == "-" || (fields[13] != "-" && mode == "pure"));
        check(number<int>(fields[14]) >= 6 && number<int>(fields[14]) <= 12);
        for (auto i : {15, 21, 22, 23})
            check(fields[i] == "0" || fields[i] == "1");
        const double takeover = number<double>(fields[24]);
        check(!takeover || count==1);
        check(takeover >= 0 && takeover < length && (mode != "teacher" || !takeover));
        check(fields[25] == "-1" || fields[25] == "0" || fields[25] == "1");
        const int lust = number<int>(fields[19]), lag = number<int>(fields[20]);
        check(lust >= -2 && lust < length && lag >= -1 && lag <= 1000);
        if (lag >= 0) {
            const auto seconds = std::to_string(lag / 1000.);
            for (auto key : {"queue_lag", "gcd_lag", "channel_lag", "default_world_lag"}) {
                args.emplace_back(std::string(key) + "=" + seconds);
                args.emplace_back(std::string(key) + "_stddev=0");
            }
        }
        args.push_back(profile);
        if (fields[22] == "1")
            for (const auto* ally : {"MID2_Rogue_Subtlety.simc", "MID2_Warrior_Fury.simc",
                                     "MID2_Mage_Frost.simc", "MID2_Hunter_Beast_Mastery.simc"}) {
                auto file = fs::path(profile).parent_path() / ally;
                check(fs::is_regular_file(file));
                args.push_back(file.string());
            }
        if (talents != "-") {
            check(!talents.empty() && talents.size() < 2048 &&
                  talents.find_first_not_of(
                      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=") ==
                      std::string::npos);
            args.push_back("talents=" + talents);
        }
        args.insert(args.end(),
                    {"threads=1", "target_error=0", "fixed_time=1", "vary_combat_length=0",
                     "deterministic=0", "report_details=1", "desired_targets=" + targets,
                     "max_time=" + seconds, "seed=" + seed, "iterations=" + std::to_string(count + 1)});
        if (lust >= -1)
            args.emplace_back(lust < 0 ? "override.bloodlust=0" : "override.bloodlust=1");
        if (lust >= 0) {
            args.emplace_back("bloodlust_time=" + fields[19]);
            args.emplace_back("bloodlust_percent=0");
        }
        std::string waves;
        int previous_end = 0;
        for (size_t i = 26; i < fields.size(); i += 3) {
            int first = number<int>(fields[i]), duration = number<int>(fields[i + 1]),
                extra = number<int>(fields[i + 2]);
            check(first >= previous_end && first < length && duration > 0 && duration <= length - first);
            check(extra >= 1 && extra <= 8 - number<int>(targets));
            previous_end = first + duration;
            if (!waves.empty())
                waves += "/";
            waves += "adds,count=" + fields[i + 2] + ",first=" + fields[i] +
                     ",duration=" + fields[i + 1] + ",cooldown=600,health=1000000000,same_duration=1";
        }
        if (!waves.empty())
            args.emplace_back("raid_events=" + waves);
        else
            args.emplace_back("fight_style=Patchwerk");
        if (fields[25] != "-1")
            args.emplace_back("override.allow_potions=" + fields[25]);
    }

    void enter() const {
        if (::mkdir(out.c_str(), 0700) || ::chdir(out.c_str()))
            _exit(74);
        int log = ::open("stderr.log", O_WRONLY | O_CREAT | O_EXCL, 0600);
        int null = ::open("/dev/null", O_RDWR);
        if (log < 0 || null < 0 || dup2(log, STDERR_FILENO) < 0 || dup2(null, STDOUT_FILENO) < 0 ||
            dup2(null, STDIN_FILENO) < 0)
            _exit(75);
        ::close(log);
        ::close(null);
        if (unsetenv("RELAY_BATCH_STDIN") != 0)
            _exit(76);
        option("RELAY_PAIR_LOG", "paired.tsv");
        option("RELAY_PAIR_BASE", seed);
        if (fields[20] != "-1")
            option("RELAY_FIXED_LAG", "1");
        if (mode == "off" && !number<double>(fields[24]))
            return;
        option("RELAY_MODE", mode == "off" ? "observe" : mode);
        option("RELAY_TAKEOVER", fields[24]);
        option("RELAY_SUMMARY", "summary.tsv");
        option("RELAY_RECORD", record);
        if (fields[12] != "-")
            option("RELAY_HEAD", fields[12]);
        if (fields[13] != "-")
            option("RELAY_STATIC", fields[13]);
        option("RELAY_QUERIES", fields[14]);
        option("RELAY_MEMORY", fields[15]);
        option("RELAY_NATURAL", fields[21]);
        option("RELAY_EXTENDED", fields[23]);
        if (mode == "pure") {
            option("RELAY_POLICY", policy);
            option("RELAY_TEMPERATURE", temperature);
            option("RELAY_SEED", policy_seed);
        }
    }
};
} // namespace

int relay_batch(std::vector<std::string>& child_args) {
    for (char** p = environ; *p; ++p) {
        const std::string_view key(*p);
        check(!key.starts_with("RELAY_") || key == "RELAY_BATCH_STDIN=1");
    }
    check(std::distance(fs::directory_iterator("/proc/self/task"), fs::directory_iterator()) == 1);
    const pid_t parent = ::getpid();
    std::cout << "READY\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        const job_t job(line);
        const pid_t child = ::fork();
        if (child < 0)
            return 71;
        if (!child) {
            if (::prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || ::getppid() != parent)
                ::_exit(72);
            job.enter();
            child_args = job.args;
            return -1; // Continue inside untouched SimC option parsing and simulation.
        }
        int status = 0;
        rusage used{};
        pid_t done;
        do {
            done = ::wait4(child, &status, 0, &used);
        } while (done < 0 && errno == EINTR);
        if (done != child)
            return 77;
        const int rc = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        std::cout << rc << '\t' << micros(used.ru_utime) << '\t' << micros(used.ru_stime) << '\t'
                  << used.ru_maxrss << '\n'
                  << std::flush;
        if (rc || !std::cout)
            return 78;
    }
    return std::cin.eof() ? 0 : 79;
}
