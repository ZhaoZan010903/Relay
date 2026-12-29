// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Offline training only. No serialization of native pointers or RNG state.
#include "decision.hpp"
#include "mechanism.hpp"
#include "simulationcraft.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace v2 {
// The fixed target_list excludes enemy pets spawned by add events.
// actor_list owns one entry per actor, including despawned enemies. This
// independent incoming-damage total is checked against native outgoing DPS.
double raid_damage(const player_t& p) {
    double total = 0;
    for (const auto* actor : p.sim->actor_list)
        if (actor->is_enemy()) total += actor->iteration_dmg_taken;
    return total;
}
void init_head(std::uint32_t schema);

float apply_head(Data, Data, Mask, std::span<float>, Data, Data,
                 std::span<const std::uint8_t>, int, std::span<float>);
namespace {
#include "targets.inc"

using Clock = std::chrono::steady_clock;
using Triple = std::array<double, 3>;
using Scores = std::array<float, 64>;
struct Frame {
    std::array<float, 512> x{};
    std::array<float, 256> z{};
    MechanismFrame m{};
};

struct Metrics {
    std::uint64_t ns = 0;
    int inferred = 0, queries = 0, labels = 0, waits = 0, actions = 0, forced = 0;
    Triple opening{}, gained{}, spent{}, overflow{};
    double wave_time = -1;
    Triple wave_resources{};
    int wave_buffs = 0, wave_cds = 0;
    double wave_damage = 0;
    double takeover_time = -1, prefix_damage = 0;
    int prefix_calls = 0, prefix_potion_used = 0, potion_used = 0;
};
template <class... Ts> void write_fields(FILE* f, const Ts&... fields) {
    if (!((std::fwrite(&fields, sizeof(fields), 1, f) == 1) && ...))
        throw std::runtime_error("short binary record");
}
FILE* create(const char* path) {
    auto* f = std::fopen(path, "wbx");
    if (!f)
        throw std::runtime_error("binary output open failed");
    return f;
}
void flush(FILE* f) {
    if (f && std::fflush(f))
        throw std::runtime_error("binary output flush failed");
}
// Keep recording and DAgger guards off the simulation's heap. Even a FILE
// allocation or a directory_iterator here can change address reuse in SimC.
int open_trace() {
    int fd = ::open("steps.bin", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0)
        throw std::runtime_error("trace output open failed");
    return fd;
}
bool single_threaded() {
    int fd = ::open("/proc/self/task", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        return false;
    char buf[4096];
    int tasks = 0;
    bool ok = false;
    while (tasks < 2) {
        long n = ::syscall(SYS_getdents64, fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0) {
            ok = n == 0 && tasks == 1;
            break;
        }
        constexpr auto name = offsetof(dirent64, d_name);
        for (size_t i = 0; i < size_t(n);) {
            unsigned short len = 0;
            if (size_t(n) - i > name)
                std::memcpy(&len, buf + i + offsetof(dirent64, d_reclen), sizeof(len));
            if (len <= name || len > size_t(n) - i) {
                ::close(fd);
                return false;
            }
            tasks += buf[i + name] != '.';
            i += len;
        }
    }
    return ::close(fd) == 0 && ok;
}
struct Job {
    std::string_view record = std::getenv("RELAY_RECORD");
    const bool dagger = record == "dagger", full = record == "full_learn";
    const bool keep = std::atoi(std::getenv("RELAY_MEMORY")),
               natural = std::atoi(std::getenv("RELAY_NATURAL"));
    const bool extended = std::atoi(std::getenv("RELAY_EXTENDED"));
    const double cutoff = std::atof(std::getenv("RELAY_TAKEOVER"));
    const int samples = std::atoi(std::getenv("RELAY_QUERIES"));
    unsigned hp_offset = 0;
    const cooldown_t* potion_cd=nullptr;
    bool potion_seen=false, looked_up=false;
    const std::uint64_t base = std::stoull(std::getenv("RELAY_PAIR_BASE"));
    FILE* metrics = create("metrics.bin");
    int file = (dagger || full || record == "learn") ? open_trace() : -1;
    int iteration = 0, slot = 0, cast_slot = -1;
    Decision label{};
    std::mt19937_64 schedule, destinations_rng;
    double duration = 0, next = 0;
    float last = -1, value = 0;
    size_t width = 0;
    Frame frame;
    Destinations destinations{};
    Mechanism mechanism{};
    std::array<float, 64 * 8> target_logits{};
    std::array<float, 8> target_scores{};

    std::array<float, 96> hist{};
    Scores prior{}, scores{};
    Metrics m{};
    Triple acquired{}, used{}, lost{};
    Clock::time_point start;
    ~Job() {
        if ((file >= 0 && ::close(file)) || std::fclose(metrics))
            ::_exit(87);
    }
    double point() {
        return cutoff + (slot + std::generate_canonical<double, 53>(schedule) * .82) *
                            (duration - cutoff) / samples;
    }
    void reset(int i, double seconds) {
        if (dagger && !single_threaded())
            throw std::runtime_error("fork requires a single-threaded process");
        iteration = i;
        duration = seconds;
        slot = 0;
        last = -1;
        schedule.seed((base + i) ^ 0xa073d153ull);
        destinations_rng.seed((base + i) ^ 0x38a627d27f543e53ull);
        destinations.spawns.clear();
        next = point();
        m = {};
        hist.fill(0);
        potion_seen=false;
    }
    bool due() {
        auto now = frame.x[0];
        if (!iteration || slot >= samples || now < next)
            return false;
        while (slot + 1 < samples && now >= cutoff + (slot + 1) * (duration - cutoff) / samples) {
            ++slot;
            next = point();
        }
        if (now < next)
            return false;
        ++slot;
        next = point();
        return true;
    }
    void save(Mask mask, int a, int b, float lp, double q) const {
        std::array<std::byte, 8192> row;
        size_t size = 0;
        auto append = [&](const void* src, size_t bytes) {
            if (bytes > row.size() - size)
                throw std::runtime_error("trace record too large");
            std::memcpy(row.data() + size, src, bytes);
            size += bytes;
        };
        auto fields = [&](const auto&... values) { (append(&values, sizeof(values)), ...); };
        fields(iteration, mask, a, b, lp, q);
        append(frame.x.data(), sizeof(float) * width);
        fields(frame.z, prior, scores, hist, label.action, value,
               frame.m, destinations.mask, cast_slot, label.cast, destinations.current,
               target_scores, destinations.entity);
        for (size_t done = 0; done < size;) {
            ssize_t n = ::write(file, row.data() + done, size - done);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("short trace record");
            done += n;
        }
    }
};
Job& job() {
    static thread_local Job j;
    return j;
}

template <class T> void send_result(int fd, T result) {
    auto n = ::write(fd, &result, sizeof(result));
    ::close(fd);
    ::_exit(n == sizeof(result) ? 0 : 85);
}
// Parent waits for a small action/target pair. Children never flush inherited streams.
template <class T, class F> bool clone_at(T& result, F child) {
    int fd[2];
    if (::pipe(fd))
        throw std::runtime_error("fork pipe");
    const auto parent = ::getpid();
    const pid_t pid = ::fork();
    if (!pid) {
        ::close(fd[0]);
        if (::prctl(PR_SET_PDEATHSIG, SIGKILL) || ::getppid() != parent)
            ::_exit(89);
        try {
            child(fd[1]);
        } catch (...) {
            ::_exit(90);
        }
        return true;
    }
    if (pid < 0)
        throw std::runtime_error("fork failed");
    ::close(fd[1]);
    int status = 0;
    pid_t done;
    do {
        done = ::waitpid(pid, &status, 0);
    } while (done < 0 && errno == EINTR);
    ssize_t n;
    do {
        n = ::read(fd[0], &result, sizeof(result));
    } while (n < 0 && errno == EINTR);
    ::close(fd[0]);
    if (done != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0 || n != sizeof(result))
        throw std::runtime_error("fork child failed");
    return false;
}
float sec(timespan_t t) {
    return std::clamp(t.total_seconds(), 0., 600.);
}
float tick(const dot_t* d) {
    if (!d || !d->is_ticking() || !d->tick_event)
        return 0;
    return sec(std::min(d->time_to_next_full_tick(), d->remains()));
}
float cast(const player_t& p) {
    return p.executing && p.executing->execute_event ? sec(p.executing->execute_event->remains()) : 0;
}
std::array<double, 9> stats(const auto& s) {
    return {s.attribute[ATTR_STRENGTH],
            s.attribute[ATTR_AGILITY],
            s.attribute[ATTR_INTELLECT],
            s.attack_power,
            s.spell_power,
            s.crit_rating,
            s.haste_rating,
            s.mastery_rating,
            s.versatility_rating};
}
Triple current(const player_t& p, Resources r) {
    Triple out{};
    for (size_t i = 0; i < 3; ++i)
        if (r[i])
            out[i] = p.resources.current[r[i]];
    return out;
}
void read_counters(const player_t& p, Resources r, Triple& gain, Triple& spend, Triple& waste) {
    for (size_t i = 0; i < 3; ++i)
        if (r[i]) {
            gain[i] = p.iteration_resource_gained[r[i]];
            spend[i] = p.iteration_resource_lost[r[i]];
            waste[i] = p.iteration_resource_overflowed[r[i]];
        }
}
} // namespace

void begin(int i, double seconds, std::uint32_t schema, player_t& player) {
    // Pinned schema indices. Reject unknown layouts before the first policy call.
    switch (schema) {
    case 4099458923u:
        job().hp_offset = 456;
        break; // death_knight_frost
    case 3405549792u:
        job().hp_offset = 357;
        break; // death_knight_unholy
    case 584270509u:
        job().hp_offset = 393;
        break; // demon_hunter_devourer
    case 198958426u:
        job().hp_offset = 408;
        break; // demon_hunter_havoc
    case 3158832888u:
        job().hp_offset = 444;
        break; // druid_balance
    case 808906095u:
        job().hp_offset = 415;
        break; // druid_feral
    case 4060003433u:
        job().hp_offset = 447;
        break; // evoker_augmentation
    case 726195443u:
        job().hp_offset = 468;
        break; // evoker_devastation
    case 3054833396u:
        job().hp_offset = 222;
        break; // hunter_beast_mastery
    case 1527556911u:
        job().hp_offset = 347;
        break; // hunter_marksmanship
    case 1650214421u:
        job().hp_offset = 237;
        break; // hunter_survival
    case 4199910657u:
        job().hp_offset = 306;
        break; // mage_arcane
    case 1340431550u:
        job().hp_offset = 209;
        break; // mage_fire
    case 3539407075u:
        job().hp_offset = 288;
        break; // mage_frost
    case 3991764180u:
        job().hp_offset = 454;
        break; // monk_windwalker
    case 1048202157u:
        job().hp_offset = 381;
        break; // paladin_retribution
    case 2812553777u:
        job().hp_offset = 418;
        break; // priest_shadow
    case 102064101u:
        job().hp_offset = 434;
        break; // rogue_assassination
    case 3956259787u:
        job().hp_offset = 464;
        break; // rogue_outlaw
    case 3485883891u:
        job().hp_offset = 0;
        break; // rogue_subtlety
    case 290221122u:
        job().hp_offset = 405;
        break; // shaman_elemental
    case 2885508025u:
        job().hp_offset = 420;
        break; // shaman_enhancement
    case 83889196u:
        job().hp_offset = 366;
        break; // warlock_affliction
    case 2907416279u:
        job().hp_offset = 290;
        break; // warlock_demonology
    case 881003603u:
        job().hp_offset = 364;
        break; // warlock_destruction
    case 667846088u:
        job().hp_offset = 488;
        break; // warrior_arms
    case 2216397765u:
        job().hp_offset = 408;
        break; // warrior_fury
    default:
        throw std::runtime_error("unknown schema");
    }
    init_head(schema);
    job().reset(i, seconds);
    job().mechanism.reset(player);
}
bool delayed() {
    return job().cutoff > 0;
}
bool prefix(player_t& p, bool observe) {
    auto& j = job();
    auto& m = j.m;
    const auto now = p.sim->current_time().total_seconds();
    if(!j.looked_up) {
      j.potion_cd=p.find_cooldown("potion");
      if(!j.potion_cd) for(const auto* a:p.action_list) {
        if(a && (a->name_str=="potion" || a->signature_str=="potion" || a->signature_str.starts_with("potion,"))) {
           j.potion_cd=a->cooldown;
           break;
        }
      }
      j.looked_up=true;
    }
    j.potion_seen |= p.potion_used || (j.potion_cd && j.potion_cd->down());
    if(j.cutoff>0 && !j.iteration) return true;
    if (now < j.cutoff) {
        ++m.prefix_calls;
        return true;
    }
    if (m.takeover_time < 0) {
        m.takeover_time = now;
        m.prefix_potion_used = j.potion_seen;
        m.prefix_damage = raid_damage(p);
    }
    return observe;
}
bool natural() {
    return job().natural;
}
bool needs_state(Mask mask) {
    return !std::has_single_bit(mask) || (job().full && job().iteration > 0);
}

void capture(player_t& p, Data x, Mask mask, Resources resources, std::span<action_t* const> skills,
             std::span<const buff_t* const> buffs, std::span<const std::string_view> dots,
             const Flights* flights, std::span<action_t* const> available, Mask secondary_only) {
    auto& j = job();
    auto& m = j.m;
    const bool forced = std::has_single_bit(mask);
    j.label = {};
    j.cast_slot = -1;
    j.target_scores.fill(0);
    j.destinations.read(p, mask, available, secondary_only);
    j.value = 0;
    j.width = x.size();
    if (x.size() > 512 || skills.size() > 32 || dots.size() > 8)
        throw std::runtime_error("schema too large");
    std::copy(x.begin(), x.end(), j.frame.x.begin());
    // Never expose fixed-end horizons or a high-precision synthetic health curve.
    auto& input = j.frame.x;
    auto bucket = [](float hp) { return 10.f * std::floor(std::clamp(hp, 0.f, 100.f) / 10.f + .5f); };
    float hp = -1;
    if (j.hp_offset) {
        if (j.hp_offset + 14 >= x.size())
            throw std::runtime_error("bad health layout");
        for (unsigned k = j.hp_offset; k < j.hp_offset + 16; k += 2) {
            input[k] = input[k - 1] > 0 ? bucket(input[k]) : 0;
            if (hp < 0 && input[k - 1] > 0)
                hp = input[k];
        }
    } else if (p.sim->target && !p.sim->target->is_add())
        hp = bucket(p.sim->target->health_percentage());
    input[1] = (input[0] < 10 || hp < 0 || hp >= 100)
                   ? 150.f
                   : std::clamp(5.f * std::floor(std::floor(input[0] / 5.f) * hp / (100.f - hp) + .5f),
                                5.f, 360.f);
    input[2] = 0;
    input[j.hp_offset ? 28:160]=j.potion_seen;
    if (!j.hp_offset) {
        constexpr std::array<float, 9> thresholds{1, 2, 3, 5, 8, 10, 14, 20, 30};
        for (unsigned i = 0; i < 9; ++i)
            input[3 + i] = input[1] <= thresholds[i];
    }
    auto& z = j.frame.z;
    z.fill(0);
    j.frame.m.fill(0);
    if (!j.extended)
        return;
    j.mechanism.read(p, skills, buffs, dots, j.frame.m, forced);
    if (!std::all_of(j.frame.m.begin(), j.frame.m.end(), [](float f) { return f >= 0 && f <= 1; }))
        throw std::runtime_error("invalid mechanism observation");
    const auto& targets = p.sim->target_non_sleeping_list;
    const auto* lust = p.buffs.bloodlust;
    z[0] = x[0];
    z[3] = lust && lust->check() ? sec(lust->remains()) : 0;
    z[4] = sec(p.gcd_ready - p.sim->current_time());
    z[5] = targets.size();
    auto* channel = p.channeling;
    auto* dot = channel && channel->target ? channel->find_dot(channel->target) : nullptr;
    if (dot && dot->is_ticking()) {
        z[6] = sec(dot->remains());
        z[8] = tick(dot);
        z[9] = sec(dot->duration());
        z[10] = dot->current_tick;
    }
    z[7] = cast(p);
    z[11] = p.queueing != nullptr;
    for (const auto* pet : p.active_pets) {
        if (!pet || pet->is_sleeping())
            continue;
        ++z[12];
        z[13] += pet->executing != nullptr;
        z[14] += pet->channeling != nullptr;
        auto t = cast(*pet);
        if (t > 0 && (!z[15] || t < z[15]))
            z[15] = t;
    }
    read_counters(p, resources, j.acquired, j.used, j.lost);
    for (size_t k = 0; k < 3; ++k)
        if (resources[k]) {
            auto r = resources[k];
            double now = p.resources.current[r], cap = p.resources.max[r];
            if (cap <= 0)
                continue;
            if (k < 2)
                z[1 + k] = now / cap;
            auto pos = 16 + 6 * k;
            z[pos] = (j.acquired[k] - m.gained[k]) / cap;
            z[pos + 1] = (j.used[k] - m.spent[k]) / cap;
            z[pos + 2] = (j.lost[k] - m.overflow[k]) / cap;
            // Reuse the native bridge's current regen value, no extra class calls.
            double regen = flights ? x[37 + 5 * k] : (k == 0 ? x[26] : 0);
            z[pos + 3] = regen / cap;
            z[pos + 4] = regen > 0 ? std::clamp((cap - now) / regen, 0., 600.) : 0;
            z[pos + 5] = now >= cap;
        }
    const auto now = stats(p.current.stats), initial = stats(p.initial.stats);
    for (size_t i = 0; i < 9; ++i)
        z[34 + i] = (now[i] - initial[i]) / std::max(1., std::abs(initial[i]));
    z[37]=flights?x[21]*1e-5f:0;
    z[38]=flights?p.cache.spell_power(SCHOOL_MAX)*1e-5:0;
    for (const auto* b : p.buff_list)
        if (b && b->check())
            ++z[43];
    for (size_t i = 0; i < std::min<size_t>(buffs.size(), 20); ++i)
        if (buffs[i] && buffs[i]->check())
            z[44 + i] = buffs[i]->check_value();
    int cds = 0;
    for (size_t i = 1; i < skills.size(); ++i) {
        const auto* a = skills[i];
        if (!a || a->background)
            continue;
        auto pos = 64 + 4 * i;
        // Only bound output actions, never background ticks, autos or travel_time().
        // Subtlety has instant direct skills. Its old module lacks a cache guard.
        z[pos] = flights ? sec(a->execute_time()) : 0;
        z[pos + 1] = flights ? sec(a->gcd()) : sec(a->trigger_gcd);
        const auto* cd = a->cooldown;
        if (cd) {
            cds += cd->down();
            if (cd->charges <= 1)
                z[pos + 2] = sec(cd->remains());
            else if (cd->recharge_event)
                z[pos + 2] = sec(cd->current_charge_remains() + (cd->charges - cd->current_charge - 1) *
                                                                    cooldown_t::cooldown_duration(cd));
        }
        if (flights)
            for (const auto* instance : (*flights)[i]) {
                z[pos + 3] += instance->num_travel_events();
            }
    }
    bool wave = false;
    for (size_t t = 0; t < std::min<size_t>(8, targets.size()); ++t) {
        auto* enemy = targets[t];
        wave = wave || enemy->is_add();
        for (size_t k = 0; k < dots.size(); ++k)
            z[192 + 8 * t + k] = tick(enemy->find_dot(dots[k], &p));
        if (p.specialization() == DRUID_FERAL) {
            z[192 + 8 * t + 6] = tick(enemy->find_dot("lunar_inspiration", &p));
            z[192 + 8 * t + 7] = tick(enemy->find_dot("moonfire", &p));
        }
    }
    if (j.last < 0 && !forced)
        m.opening = current(p, resources);
    if (wave && !forced && m.wave_time < 0) {
        m.wave_time = x[0];
        m.wave_resources = current(p, resources);
        m.wave_buffs = z[43];
        m.wave_cds = cds;
        m.wave_damage = raid_damage(p);
    }
    if (!std::all_of(z.begin(), z.end(), [](float f) { return std::isfinite(f); }))
        throw std::runtime_error("nonfinite extended observation");
}

Data features() {
    auto& j = job();
    return {j.frame.x.data(), j.width};
}
std::span<float> prior() {
    auto& j = job();
    j.start = Clock::now();
    return j.prior;
}

Decision annotation(int id, const action_t* a) {
    if (id < 0 || id >= 64)
        return {};
    const auto& d = job().destinations;
    const Decision label{id, d.mask[id] && a ? d.slot(a->target) : -1};
    if (!d.valid(label))
        throw std::runtime_error("teacher selected an unavailable target for " +
                                 (a ? a->name_str : std::string("wait")) +
                                 " id=" + std::to_string(id) + " actual=" + std::to_string(label.cast) +
                                 " current=" + std::to_string(d.current) + " mask=" +
                                 std::to_string(d.mask[id]));
    return label;
}

// Policy and target use independent streams, both separate from the simulation
// and expert scheduling. The logged likelihood is that of the joint choice.
int choose_destination(Job& j, unsigned action, float temperature, float& logp) {
    const auto options = j.destinations.mask[action];
    if (!options)
        return -1;
    const auto current = j.destinations.current;
    int best = current >= 0 && (options & (1u << current)) ? current : std::countr_zero(options);
    auto& scores = j.target_scores;
    bool deterministic = true;
    for (auto bits = options; bits; bits &= bits - 1) {
        int t = std::countr_zero(bits);
        scores[t] = j.target_logits[action * 8 + t];
        if (!std::isfinite(scores[t]))
            throw std::runtime_error("nonfinite target score");
        deterministic &= scores[t] == (t == best ? 0.f : -1e9f);
    }
    for (auto bits = options; bits; bits &= bits - 1) {
        int t = std::countr_zero(bits);
        if (scores[t] > scores[best])
            best = t;
    }
    if (!target_policy() || !temperature || std::has_single_bit(options) || deterministic)
        return best;
    std::array<double, 8> mass{};
    double total = 0;
    for (auto bits = options; bits; bits &= bits - 1) {
        int t = std::countr_zero(bits);
        mass[t] = std::exp((double(scores[t]) - scores[best]) / temperature);
        total += mass[t];
    }
    const double draw = std::generate_canonical<double, 53>(j.destinations_rng) * total;
    int selected = best;
    double sum = 0;
    for (int t = 0; t < 8; ++t)
        if (mass[t] > 0) {
            selected = t;
            sum += mass[t];
            if (sum > draw)
                break;
        }
    logp += static_cast<float>(std::log(mass[selected] / total));
    return selected;
}

int choose(int n, Mask mask, float temperature, double uniform, float& logp,
           const std::function<Decision()>& expert) {
    auto& j = job();
    if (n < 1 || n > 64 || !mask || (n < 64 && mask >> n) || !(uniform >= 0 && uniform < 1))
        throw std::runtime_error("invalid sample");
    j.scores = j.prior;
    j.value = apply_head(features(), j.frame.z, mask, std::span(j.scores).first(n), j.hist, j.frame.m,
                         j.destinations.mask, j.destinations.current, j.target_logits);
    int best = std::countr_zero(mask);
    for (int i = 0; i < n; ++i) {
        if (!(mask & (1ull << i))) {
            j.scores[i] = 0;
            continue;
        }
        if (!std::isfinite(j.scores[i]) || !std::isfinite(j.value))
            throw std::runtime_error("nonfinite policy");
        if (j.scores[i] > j.scores[best])
            best = i;
    }
    int chosen = best;
    logp = 0;
    if (temperature > 0) {
        double total = 0;
        std::array<double, 64> mass{};
        for (int i = 0; i < n; ++i)
            if (mask & (1ull << i)) {
                mass[i] = std::exp((double(j.scores[i]) - j.scores[best]) / temperature);
                total += mass[i];
            }
        double sum = 0;
        for (int i = 0; i < n; ++i)
            if (mass[i] > 0) {
                sum += mass[i];
                chosen = i;
                if (sum > uniform * total)
                    break;
            }
        logp = static_cast<float>(std::log(mass[chosen] / total));
    }
    j.cast_slot = choose_destination(j, chosen, temperature, logp);
    if (std::has_single_bit(mask))
        return chosen;
    j.m.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - j.start).count();
    ++j.m.inferred;
    if (j.dagger && j.due()) {
        ++j.m.queries;
        clone_at(j.label, [&](int fd) { send_result(fd, expert()); });
        if (j.label.action >= 0) {
            if (j.label.action >= n || !(mask & (1ull << j.label.action)) ||
                !j.destinations.valid(j.label))
                throw std::runtime_error("invalid expert");
            ++j.m.labels;
        }
    }
    return chosen;
}

void aim(player_t& p, action_t& action, unsigned id) {
    const auto& j = job();
    const auto& d = j.destinations;
    if (id >= 64 || !d.valid({int(id), j.cast_slot}) || p.target != d.primary)
        throw std::runtime_error("invalid cast selection");
    if (j.cast_slot < 0) {
        // Nondirected utilities can carry a nominal enemy pointer in SimC.
        if (action.target && action.target->is_enemy() && action.target != p.target)
            action.set_target(p.target);
        return;
    }
    auto* enemy = d.actors[j.cast_slot];
    if (!enemy || !enemy->is_enemy() || enemy->is_sleeping() || d.slot(enemy) != j.cast_slot ||
        (enemy->debuffs.invulnerable && enemy->debuffs.invulnerable->check()))
        throw std::runtime_error("cast target despawned");
    if (action.target != enemy) {
        action.set_target(enemy);
        // As in SimC select_target(), a redirected AoE can have child lists
        // containing the old enemy as their first element.
        if (target_policy())
            for (auto* child : action.child_action)
                child->target_cache.is_valid = false;
    }
}

void commit(player_t& p, const action_t* selected, int chosen, Mask mask, float logp, bool teacher) {
    auto& j = job();
    auto& m = j.m;
    bool forced = std::has_single_bit(mask);
    m.forced += forced;
    m.waits += chosen == 0;
    m.actions += chosen != 0;
    if (forced && (!j.full || !j.iteration))
        return;
    const auto submitted = annotation(chosen, selected);
    if (teacher) {
        j.label = submitted;
        j.cast_slot = submitted.cast;
    }
    if (submitted.cast != j.cast_slot || p.target != j.destinations.primary)
        throw std::runtime_error("submitted destination differs from the sampled decision");
    if (j.file >= 0 && j.iteration)
        j.save(mask, chosen, chosen, logp, 0);
    if (forced)
        return;
    if (j.extended)
        j.mechanism.commit();
    m.gained = j.acquired;
    m.spent = j.used;
    m.overflow = j.lost;
    const auto& z = j.frame.z;
    if (j.keep) {
        std::copy_backward(j.hist.begin(), j.hist.end() - 8, j.hist.end());
        const std::array<float, 8> event{
            float(chosen), j.last >= 0 ? z[0] - j.last : 0, z[1], z[2], z[3], z[4], z[5], 1};
        std::copy(event.begin(), event.end(), j.hist.begin());
    }
    j.last = z[0];
}

void finish(player_t& p, Resources resources, double duration, double damage) {
    auto& j = job();
    (void)duration;
    (void)damage;
    auto& m = j.m;
    j.mechanism.finish(p, j.iteration);
    read_counters(p, resources, m.gained, m.spent, m.overflow);
    write_fields(j.metrics, j.iteration, m.ns, m.inferred, m.queries, m.labels, m.waits, m.actions,
                 m.forced, m.opening, m.gained, m.spent, m.overflow, m.wave_time, m.wave_resources,
                 m.wave_buffs, m.wave_cds, m.wave_damage, m.takeover_time, m.prefix_damage,
                 m.prefix_calls, m.prefix_potion_used, int(j.potion_seen || p.potion_used));
    flush(j.metrics);
}
} // namespace v2
