// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Read only pre-combat fields of pristine SimC. No policy, trace or outcome I/O.
#include "class_modules/class_module.hpp"
#include "dbc/dbc.hpp"
#include "dbc/item_set_bonus.hpp"
#include "item/item.hpp"
#include "item/special_effect.hpp"
#include "player/player.hpp"
#include "player/set_bonus.hpp"
#include "player/talent.hpp"
#include "player/unique_gear.hpp"
#include "sim/sim.hpp"
#include "sim/sim_control.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

static void inspect(sim_t& sim, const fs::path& profile) {
  std::vector<std::string> args{profile.string()};
  if (profile.parent_path().filename() == "evoker_augmentation")
    for (auto name: {"MID2_Rogue_Subtlety.simc", "MID2_Warrior_Fury.simc",
                     "MID2_Mage_Frost.simc", "MID2_Hunter_Beast_Mastery.simc"})
      args.emplace_back((profile.parent_path() / name).string());
  args.insert(args.end(), {"threads=1", "iterations=1", "max_time=1", "fixed_time=1",
                           "vary_combat_length=0", "seed=892513", "override.bloodlust=0"});
  sim_control_t ctrl;
  ctrl.options.parse_args(args);
  hotfix::apply();
  sim.setup(&ctrl);
  if (!sim.execute() || sim.rethrow_exception_queue() || sim.canceled || sim.overrides.bloodlust)
    throw std::runtime_error("SimC rejected profile");
  const auto& p = *sim.player_no_pet_list[0];
  std::ofstream out("result.tsv");
  out.precision(15);
  out << "actor " << p.specialization() << ' ' << p.true_level << ' ' << sim.player_no_pet_list.size()
      << ' ' << p.talents_str << '\n';
  for (auto h: p.player_sub_trees) out << "hero " << h << '\n';
  for (auto [tree,id,r]: p.player_traits) {
    auto rank = tree == talent_tree::SELECTION ? r : p.find_talent_spell(id).rank();
    if (rank) out << "trait " << id << ' ' << rank << '\n';
  }
  for (auto& item: p.items) {
    if (!item.active()) continue;
    auto id = item.parsed.data.id;
    if (!id || dbc_item_data_t::find(id, false).id != id || !item.is_valid_type())
      throw std::runtime_error("invalid DBC item");
    out << "item " << item.slot_name() << ' ' << id << ' ' << item.item_level()
        << ' ' << item.parsed.data.id_set << '\n';
    for (auto e: item.parsed.special_effects) {
      if (e->type == SPECIAL_EFFECT_NONE || e->type == SPECIAL_EFFECT_FALLBACK) continue;
      out << "effect " << item.slot_name() << ' ' << e->spell_id << ' ' << e->type << ' '
          << e->source << ' ' << e->is_custom() << ' ' << e->is_stat_buff() << ' '
          << (e->execute_action != nullptr) << ' ' << (e->custom_buff != nullptr) << ' '
          << e->cooldown().total_seconds() << ' ' << e->duration().total_seconds() << ' '
          << e->rppm() << ' ' << e->proc_chance() << ' ' << e->max_stack() << '\n';
    }
  }
  for (auto set: p.sets->enabled_set_bonus_data())
    out << "set " << set->set_id << ' ' << set->bonus << ' ' << set->spell_id << ' ' << set->tier << '\n';
  auto stats = [&](auto name, const gear_stats_t& s) {
    out << name << ' ' << s.attribute[ATTR_STRENGTH] << ' ' << s.attribute[ATTR_AGILITY] << ' '
        << s.attribute[ATTR_INTELLECT] << ' ' << s.attribute[ATTR_STAMINA] << ' '
        << s.crit_rating << ' ' << s.haste_rating << ' ' << s.mastery_rating << ' '
        << s.versatility_rating << ' ' << s.armor << ' ' << s.attack_power << ' ' << s.spell_power << '\n';
  };
  stats("gear", p.total_gear);
  stats("initial", p.initial.stats);
  for (auto w: {&p.main_hand_weapon, &p.off_hand_weapon})
    out << "weapon " << w->type << ' ' << w->dps << ' ' << w->swing_time.total_seconds() << '\n';
  out.close();
  if (!out) throw std::runtime_error("output");
}

int main() {
  sim_t sim;
  dbc::init();
  module_t::init();
  unique_gear::register_hotfixes();
  unique_gear::register_special_effects();
  unique_gear::sort_special_effects();
  std::string line;
  while (std::getline(std::cin, line)) {
    auto pid = fork();
    if (pid < 0) return 1;
    if (!pid) {
      if (!freopen("/dev/null", "w", stdout)) _exit(2);
      try {
        inspect(sim, line);
        _exit(0);
      } catch (const std::exception& e) {
        int8_t code = 1;
        util::print_chained_exception(e, stderr, code);
        std::cerr << '\n';
        _exit(3);
      }
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return 2;
    std::cout << status << std::endl;
  }
  unique_gear::unregister_special_effects();
}
