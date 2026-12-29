#!/usr/bin/env python3
"""从固定版 MID2 的公开配置生成逐专精动作表、特征顺序和公共步骤清单。"""

import argparse
import hashlib
import json
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSIONS = ("v1", "v2", "v2.1", "v3", "v3.1", "v4", "v4.1", "v4.2", "v4.3", "v4.4")
# 按固定的原生表达式诊断清单追加反应读数。仅使用原有玩家增益实例。
REACTIONS = {
    "death_knight_frost": ("killing_machine", "rime"),
    "death_knight_unholy": ("sudden_doom",),
    "druid_feral": ("clearcasting",),
    "mage_arcane": ("arcane_salvo", "clearcasting"),
    "mage_fire": ("heat_shimmer", "heating_up", "hot_streak", "pyroclasm"),
    "mage_frost": ("brain_freeze", "fingers_of_frost", "glacial_spike", "icicles"),
    "warlock_affliction": ("shard_instability",),
    "warlock_demonology": ("demonic_core",),
}
DEVOURER_COLUMNS = (
    "soul_fragments",
    "action_reap_souls_consumed",
    "active_dot_soul_immolation",
    "void_metamorphosis_base_drain_ps",
    "buff_void_metamorphosis_stack_max_stack",
    "buff_voidfall_spending_react",
    "action_pick_up_fragment_since_used",
    "action_void_ray_since_used",
    "buff_metamorphosis_since_trigger",
    "action_void_ray_execute_time",
    "gcd_max",
)
BEAST_COLUMNS = (
    "howl_summon_ready",
    "howl_summon_ready_bear",
    "howl_summon_ready_wyvern",
    "howl_summon_ready_boar",
    "buff_natures_ally_react",
    "buff_hogstrider_stack",
    "buff_hogstrider_remains",
    "buff_wyverns_cry_up",
    "buff_wyverns_cry_remains",
    "buff_stampede_incoming_up",
)
# 两份配置由固定版原生生成器从未启用的 MID2 模板导出，必须显式选择。
EXPERIMENTAL = {
    "druid_balance": (
        "balance.simc",
        "d744f93b46f5e44090b17cf640bd1bbe8cbaccc11d13905a7e490f1c78eae168",
    ),
    "evoker_devastation": (
        "devastation.simc",
        "762b441e677dff0497f34fb1f31a894bb5a0e6c34c4e985eaa123b93323f65dc",
    ),
}
EMPOWERED = {"eternity_surge", "fire_breath"}
TEAM_SPEC = "evoker_augmentation"
TEAM = (
    (
        "evoker_augmentation",
        "augmentation.simc",
        "b77d75b24701ba41269f906257af20018a0bc0292ef0558170cf64d35b2a8d87",
    ),
    (
        "rogue_subtlety",
        "MID2_Rogue_Subtlety.simc",
        "3f48317c5c2cd10271e663816f24c5983be9c04ac969e7beead3501225249477",
    ),
    (
        "warrior_fury",
        "MID2_Warrior_Fury.simc",
        "642cc3ec5aa2758b33ea8468c67bc42f9dc880a9d6699806a707bf79a585992a",
    ),
    (
        "mage_frost",
        "MID2_Mage_Frost.simc",
        "f68bca12b45ba2f9a69bc5c5e807c1fdf2b7c521d7168b350fd9194bb9c28c2b",
    ),
    (
        "hunter_beast_mastery",
        "MID2_Hunter_Beast_Mastery.simc",
        "f83e520990e37d22a0d7a2c505dbd1cda13e86086ccfb87a26286caac051fcea",
    ),
)
ALLY_FIELDS = (
    "active",
    "prescience_up",
    "prescience_remains",
    "ebon_might_up",
    "ebon_might_remains",
    "shifting_sands_up",
    "shifting_sands_remains",
    "burst_up",
    "burst_remains",
)
KEY = re.compile("[a-z][a-z0-9_]*")
ACTION = re.compile(r"actions(?:\.([A-Za-z0-9_]+))?\+?=/?(.+)")
FLOW = {"call_action_list", "run_action_list"}
VARIABLES = {"variable", "cycling_variable"}
WAITS = {"wait", "pool_resource", "wait_until_ready", "wait_for_cooldown"}
SPECIAL = {"retarget", "retarget_auto_attack", "cancel_action", "cancel_buff"}
FIXED = {
    "auto_attack",
    "auto_shot",
    "potion",
    "use_item",
    "use_items",
    "fireblood",
    "berserking",
    "blood_fury",
    "ancestral_call",
    "invoke_external_buff",
}
# 按职业显式保留准备动作。输出技能不能从自定义配置进入白名单。
SETUP = {
    "rogue": {"stealth", "apply_poison"},
    "druid": {"cat_form", "prowl"},
    "shaman": {"lightning_shield"},
}
RESOURCES = {
    "rogue": "energy combo_point",
    "priest": "mana insanity",
    "mage": "mana",
    "druid": "energy combo_point mana",
    "monk": "energy chi",
    "shaman": "mana maelstrom",
    "hunter": "focus",
    "warlock": "mana soul_shard",
    "warrior": "rage",
    "paladin": "mana holy_power",
    "demon_hunter": "fury",
    "death_knight": "rune runic_power",
    "evoker": "mana essence",
}
EXTRA_BUFFS = {
    "rogue": "stealth vanish subterfuge slice_and_dice cold_blood supercharge_1 supercharge_2",
    "rogue_subtlety": (
        "premeditation shadow_dance shadow_blades ancient_arts lingering_shadow "
        "shadow_techniques darkest_night find_weakness the_rotten master_of_shadows "
        "shadow_focus the_first_dance flawless_form escalating_blade silent_storm "
        "lingering_darkness unshakeable_drive momentum_of_despair symbolic_victory "
        "cloud_cover disorienting_strikes echoing_reprimand acrobatic_strikes"
    ),
    "rogue_assassination": "blindside envenom darkest_night scent_of_blood lingering_darkness",
    "rogue_outlaw": (
        "adrenaline_rush blade_flurry roll_the_bones opportunity audacity between_the_eyes "
        "loaded_dice broadside buried_treasure grand_melee ruthless_precision skull_and_crossbones true_bearing"
    ),
    "priest_shadow": (
        "voidform power_infusion mind_devourer entropic_rift devouring_plague "
        "dark_evangelism mind_flay_insanity shadowy_insight ancient_madness twist_of_fate"
    ),
}
EXTRA_DEBUFFS = {
    "rogue_subtlety": "deathstalkers_mark fazed",
    "rogue_assassination": "deathstalkers_mark deathmark",
    "rogue_outlaw": "fazed",
}
EXTRA_DOTS = {
    "rogue_subtlety": "goremaws_bite",
    "rogue_assassination": "garrote rupture deathmark kingsbane deadly_poison",
    "priest_shadow": "shadow_word_pain vampiric_touch shadow_word_madness",
}
BASE = [
    "elapsed",
    "fight_remains",
    "fixed_duration",
    "off_gcd",
    "while_casting",
    "gcd_remains",
    "in_combat",
    "moving",
    "targets",
    "targets_1",
    "targets_2",
    "targets_3",
    "targets_4",
    "targets_5",
    "targets_6plus",
    "health_pct",
    "caster",
    "primary_resource",
    "agility",
    "intellect",
    "strength",
    "attack_power",
    "attack_crit",
    "spell_crit",
    "attack_haste",
    "spell_haste",
    "mastery",
    "versatility",
    "potion_used",
    "channeling",
    "casting",
    "previous_gcd",
    "previous_off_gcd",
]
RESOURCE_FIELDS = ("current", "max", "deficit", "pct", "regen")
ACTION_FIELDS = (
    "legal_{}",
    "type_{}",
    "resource_{}",
    "cost_{}",
    "base_cast_{}",
    "trigger_gcd_{}",
    "cd_{}_ready",
    "cd_{}_remains",
    "cd_{}_charges_fractional",
    "cd_{}_recharge",
    "cd_{}_effective_duration",
    "last_gcd_{}",
    "last_off_gcd_{}",
)


def words(table, name):
    return set(table.get(name, "").split())


def profile_type(path):
    text = path.read_text(encoding="utf8")
    owner = re.search(r'^([a-z_]+)="', text, re.MULTILINE)
    spec = re.search(r"^spec=([a-z_]+)$", text, re.MULTILINE)
    role = re.search(r"^role=([a-z_]+)$", text, re.MULTILINE)
    if not owner or not spec or not role or role[1] not in ("spell", "attack"):
        return None
    cls = {"deathknight": "death_knight", "demonhunter": "demon_hunter"}.get(
        owner[1], owner[1]
    )
    name = f"{cls}_{spec[1]}"
    if cls not in RESOURCES or not KEY.fullmatch(name):
        raise ValueError(f"暂未支持的角色 {name}")
    return cls, name, role[1]


def profiles(folder, extra_dir=None):
    if (folder / "MID2").is_dir():
        folder = folder / "MID2"
    result = {}
    for path in sorted(folder.glob("MID2_*.simc")):
        meta = profile_type(path)
        if meta is None:
            continue
        _, name, _ = meta
        if path.stem[5:].lower() == name:
            result[name] = path
    if not result:
        raise ValueError(f"未找到 MID2 标准输出配置 {folder}")
    if extra_dir is not None:
        for name, (filename, digest) in EXPERIMENTAL.items():
            path = extra_dir / filename
            if name in result or path.is_symlink():
                raise ValueError(f"补充配置重名或指向符号链接 {name}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"补充配置未通过固定版本校验 {path}")
            _, actual, role = profile_type(path)
            if name != actual or role != "spell":
                raise ValueError(f"补充专精或职责不匹配 {path}")
            result[name] = path
    return result


def action_key(spec, signature):
    skill = signature.partition(",")[0]
    if (spec == "evoker_devastation" and skill in EMPOWERED) or (
        spec == TEAM_SPEC and skill == "fire_breath"
    ):
        ranks = re.findall(r",empower_to=([^,]+)", signature)
        if len(ranks) != 1 or ranks[0] not in ("1", "2", "3", "4"):
            raise ValueError(f"蓄力技能需要明确且唯一的档位 {signature}")
        return f"{skill}_rank_{ranks[0]}"
    return skill


def team_profiles(folder, team_dir):
    if (folder / "MID2").is_dir():
        folder = folder / "MID2"
    paths = []
    for i, (name, filename, digest) in enumerate(TEAM):
        path = (team_dir if i == 0 else folder) / filename
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"增辉队伍配置未通过固定版本校验 {path}")
        if profile_type(path)[1] != name:
            raise ValueError(f"增辉队伍专精与文件不匹配 {path}")
        paths.append(path)
    return paths


def actions(text):
    result = []
    for line in text.splitlines():
        if not line.startswith("actions"):
            continue
        match = ACTION.fullmatch(line.strip())
        if not match:
            raise ValueError("无法解析动作行")
        group, sig = match[1] or "default", match[2]
        if group == "precombat":
            continue
        name = sig.partition(",")[0]
        if not KEY.fullmatch(name):
            raise ValueError(f"无法解析技能名 {name}")
        opt_name = re.search(r"(?:^|,)name=([A-Za-z0-9_]+)(?:,|$)", sig)
        result.append((group, name, opt_name[1] if opt_name else "", sig))
    return result


def project(rows, fixed):
    """只保留通往公共步骤的调用及这些表达式真正引用的变量。"""
    kept = {r for r in rows if r[1] in fixed}
    while True:
        groups = {g for g, _, _, _ in kept}
        needed = {
            v
            for _, _, _, line in kept
            for v in re.findall(r"\bvariable\.([a-z0-9_]+)", line)
        }
        prior = len(kept)
        for row in rows:
            _, name, target, _ = row
            if (
                name in FLOW
                and target in groups
                or name in VARIABLES
                and target in needed
            ):
                kept.add(row)
        if len(kept) == prior:
            break
    result = []
    for group, name, _, line in sorted(kept):
        if "time_to_sht" in line or re.search(r"\b(?:random|rng)\b", line):
            raise ValueError("公共步骤引用随机表达式")
        kind = "variable" if name in VARIABLES else "route" if name in FLOW else "fixed"
        result.append({"list": group, "kind": kind, "line": line})
    return result


def columns(direct, resources, buffs, debuffs, dots, slots):
    x = list(BASE)
    for name in resources:
        x.extend(f"{name}_{field}" for field in RESOURCE_FIELDS)
    for name in direct:
        x.extend(field.format(name) for field in ACTION_FIELDS)
    for name in buffs:
        x.extend(f"buff_{name}_{field}" for field in ("up", "stack", "remains"))
    for i in range(1, slots + 1):
        slot = f"target_{i}"
        x.extend(
            [slot + "_active", slot + "_primary", slot + "_attackable", "legal_" + slot]
        )
        for name in debuffs:
            x.extend(f"{slot}_debuff_{name}_{field}" for field in ("stack", "remains"))
        for name in dots:
            x.extend(f"{slot}_dot_{name}_{field}" for field in ("stack", "remains"))
    return x


def cast_columns(direct, slots):
    """只在已有字段末尾追加。投影旧演员时可以完整保留原权重顺序。"""
    x = [
        "casting_action",
        "cast_remains",
        "casting_target_slot",
        "channeling_action",
        "channel_remains",
        "channeling_target_slot",
    ]
    for skill in direct:
        x.extend(["in_flight_count_" + skill, "in_flight_primary_" + skill])
    for i in range(1, slots + 1):
        x.extend([f"target_{i}_health_known", f"target_{i}_health_pct"])
    return x


def talent_columns(fields):
    result = [f"hero_tree_{row['id']}_{row['name']}" for row in fields["heroes"]]
    result.extend(f"trait_{row['id']}_{row['name']}_rank" for row in fields["traits"])
    return result


def supplemental_columns(spec, slots):
    if spec != "druid_feral":
        return []
    return [
        f"target_{i}_dot_{dot}_{field}"
        for i in range(1, slots + 1)
        for dot in ("lunar_inspiration", "moonfire")
        for field in ("stack", "remains")
    ]


def schema(path, version="v1"):
    if version not in VERSIONS:
        raise ValueError("通用决策桥版本无效")
    meta = profile_type(path)
    if not meta:
        raise ValueError("需要输出专精的固定配置")
    cls, name, role = meta
    if name in EXPERIMENTAL and version != "v3":
        raise ValueError("补充专精仅支持第三版实验程序")
    if (name == TEAM_SPEC and version not in ("v3", "v3.1")) or (
        name != TEAM_SPEC and version == "v3.1"
    ):
        raise ValueError("第三版团队修订仅支持增辉固定队伍")
    text = path.read_text(encoding="utf8")
    rows = actions(text)
    names = {action_key(name, r[3]) for r in rows}
    if name == TEAM_SPEC:
        names.remove("prescience")
        names.update("prescience_" + ally for ally, _, _ in TEAM)
    fixed = names & (FIXED | SETUP.get(cls, set()))
    # 奥法可在实际施法期间明确请求取消。其他公共动作和技能编号保持不变。
    special = SPECIAL if version == "v1" else SPECIAL - {"cancel_action"}
    if version == "v3.1":
        if [r[2] for r in rows if r[1] == "cancel_buff"] != ["tip_the_scales"]:
            raise ValueError("团队程序仅支持原生 tip_the_scales 取消动作")
        special = special - {"cancel_buff"}
    direct = sorted(names - fixed - FLOW - VARIABLES - WAITS - special)
    resources = (
        ["mana", "astral_power"] if name == "druid_balance" else RESOURCES[cls].split()
    )
    buffs = sorted(
        set(re.findall(r"\bbuff\.([a-z][a-z0-9_]+)\.", text))
        | {"bloodlust"}
        | words(EXTRA_BUFFS, cls)
        | words(EXTRA_BUFFS, name)
    )
    debuffs = sorted(
        set(re.findall(r"\bdebuff\.([a-z][a-z0-9_]+)\.", text))
        | words(EXTRA_DEBUFFS, name)
    )
    if name == TEAM_SPEC:
        debuffs.remove("prescience")
    dots = sorted(
        set(re.findall(r"\b(?:dot|active_dot)\.([a-z][a-z0-9_]+)\b", text))
        | words(EXTRA_DOTS, name)
    )
    slots = 8
    while slots:
        features = columns(direct, resources, buffs, debuffs, dots, slots)
        if len(features) <= 512:
            break
        slots -= 1
    if version in ("v3", "v3.1", "v4", "v4.1", "v4.2", "v4.3", "v4.4"):
        features += cast_columns(direct, slots)
        if name == TEAM_SPEC:
            features += [
                f"ally_{i}_{field}"
                for i in range(1, len(TEAM) + 1)
                for field in ALLY_FIELDS
            ]
        if len(features) > 512:
            raise ValueError(f"{name} 无法在保持原字段和目标槽时追加施法状态")
    metadata = {}
    if version in ("v4", "v4.1", "v4.2", "v4.3", "v4.4"):
        fields = json.loads((HERE / "traits.json").read_bytes())[name]
        tail = talent_columns(fields)
        tail += supplemental_columns(name, slots)
        if version in ("v4.1", "v4.2", "v4.3", "v4.4") and name == "rogue_outlaw":
            tail.append("rtb_buffs")
        if version in ("v4.2", "v4.3", "v4.4") and name == "hunter_beast_mastery":
            tail.extend(BEAST_COLUMNS)
        if version in ("v4.3", "v4.4") and name in REACTIONS:
            values = list(REACTIONS[name])
            if not set(values) <= set(buffs) or values != sorted(set(values)):
                raise ValueError(f"{name} 必须使用已观测增益的有序无重复清单")
            metadata["reactive_buffs"] = values
            tail.extend(f"buff_{key}_react" for key in values)
        if version == "v4.4" and name == "demon_hunter_devourer":
            tail.extend(DEVOURER_COLUMNS)
        if name == "druid_feral":
            metadata["supplemental_dots"] = ["lunar_inspiration", "moonfire"]
        if (
            not fields["heroes"]
            or not fields["traits"]
            or len(features) + len(tail) > 512
        ):
            raise ValueError(f"{name} 天赋字段缺失或超过模型维度上限")
        features.extend(tail)
        metadata["talent_fields"] = fields
    cmds = ["wait", *direct, *(f"target_{i}" for i in range(1, slots + 1))]
    if not direct or not slots or len(cmds) > 64:
        raise ValueError(f"{name} 超出模型输入输出范围")
    for keys in (cmds, features):
        if len(keys) != len(set(keys)) or not all(KEY.fullmatch(k) for k in keys):
            raise ValueError(f"{name} 的动作或特征有重复或异常名称")
    raw = "\n".join(["features", *features, "actions", *cmds]) + "\n"
    return {
        "version": int(version[1:].split(".")[0]),
        "engine_version": f"generic-{version[1:]}",
        **metadata,
        **({"experimental": True} if name in EXPERIMENTAL or name == TEAM_SPEC else {}),
        **(
            {
                "reward": "team_damage",
                "roster": [
                    {"specialization": spec, "profile": filename, "sha256": digest}
                    for spec, filename, digest in TEAM
                ],
            }
            if name == TEAM_SPEC
            else {}
        ),
        "schema_id": zlib.crc32(raw.encode()),
        "specialization": name,
        "role": role,
        "profile": path.name,
        "profile_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "resources": resources,
        "buffs": buffs,
        "debuffs": debuffs,
        "dots": dots,
        "target_slots": slots,
        "direct_actions": direct,
        "fixed_actions": sorted(fixed),
        "special_actions": sorted(names & special),
        "projection": project(rows, fixed),
        "actions": cmds,
        "pure_actions": cmds,
        "mixed_actions": [],
        "features": features,
    }


def catalog(folder, version="v1", extra_dir=None, team_dir=None):
    if team_dir is not None:
        if extra_dir is not None or version not in ("v3", "v3.1"):
            raise ValueError("独立团队实验仅能单独使用第三版")
        return {TEAM_SPEC: schema(team_profiles(folder, team_dir)[0], version)}
    return {
        name: schema(path, version)
        for name, path in profiles(folder, extra_dir).items()
    }


def cpp_header(items):
    """同一清单生成 C++ 声明和训练字段，避免手工维护两份顺序。"""
    talents = any("talent_fields" in item for item in items.values())
    reactions = any(
        item["engine_version"] in ("generic-4.3", "generic-4.4")
        for item in items.values()
    )
    lines = [
        "#pragma once",
        "namespace relay_generic {",
        "enum class op_t { fixed, variable, route };",
        "struct rule_t { std::string_view list, line; op_t op; };",
        "struct spec_t {",
        "  std::string_view name;",
        "  bool caster;",
        "  std::uint32_t schema_id;",
        "  unsigned width, slots;",
        "  std::vector<resource_e> resources;",
        "  std::vector<std::string_view> actions, fixed, buffs, debuffs, dots;",
        "  std::vector<rule_t> projection;",
        *(["  std::vector<unsigned> hero_trees, trait_ids;"] if talents else []),
        *(["  std::vector<unsigned> reactive_buffs;"] if reactions else []),
        "  unsigned direct_end() const { return static_cast<unsigned>( actions.size() ) - slots; }",
        "};",
        "static const spec_t& spec_for( specialization_e id ) {",
        "  switch ( id ) {",
    ]
    for name, item in sorted(items.items()):
        lines.append(f"    case {name.upper()}: {{")
        lines.append("      static const spec_t spec{")
        caster = "true" if item["role"] == "spell" else "false"
        lines.append(
            f'        "{name}", {caster}, {item["schema_id"]}u, {len(item["features"])}u, {item["target_slots"]}u,'
        )
        lines.append(
            "        { "
            + ", ".join("RESOURCE_" + key.upper() for key in item["resources"])
            + " },"
        )
        for group in ("actions", "fixed_actions", "buffs", "debuffs", "dots"):
            lines.append(
                "        { " + ", ".join(json.dumps(x) for x in item[group]) + " },"
            )
        lines.append("        {")
        for rule in item["projection"]:
            group, line = json.dumps(rule["list"]), json.dumps(rule["line"])
            lines.append(f"          {{ {group}, {line}, op_t::{rule['kind']} }},")
        if talents:
            lines.append("        },")
            for kind in ("heroes", "traits"):
                ids = ", ".join(str(x["id"]) + "u" for x in item["talent_fields"][kind])
                lines.append("        { " + ids + " },")
        else:
            lines.append("        }")
        if reactions:
            indexes = ", ".join(
                str(item["buffs"].index(x)) + "u"
                for x in item.get("reactive_buffs", [])
            )
            lines.append("        { " + indexes + " },")
        lines.extend(["      };", "      return spec;", "    }"])
    lines.extend(
        [
            '    default: throw std::runtime_error( "未编译此专精的决策清单" );',
            "  }",
            "}",
            "}",
            "",
        ]
    )
    return "\n".join(lines).encode("utf8")


def write_catalog(items, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name, item in items.items():
        with (folder / f"{name}.json").open("x", encoding="utf8") as out:
            out.write(json.dumps(item, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        required=True,
        type=Path,
        help="固定版源码的 profiles 或 profiles/MID2 目录",
    )
    parser.add_argument("--out", type=Path, help="为 JSON 清单新建目录")
    parser.add_argument("--version", choices=VERSIONS, default="v1")
    parser.add_argument("--extra-dir", type=Path, help="追加核准的第三版补充实验配置")
    parser.add_argument("--team-dir", type=Path, help="仅生成增辉五人团队实验的清单")
    args = parser.parse_args()
    items = catalog(args.profiles, args.version, args.extra_dir, args.team_dir)
    if args.out:
        write_catalog(items, args.out)
    print("专精\t特征\t动作\t目标槽\t校验值")
    for key, item in items.items():
        print(
            key,
            len(item["features"]),
            len(item["actions"]),
            item["target_slots"],
            item["schema_id"],
            sep="\t",
        )


if __name__ == "__main__":
    main()
