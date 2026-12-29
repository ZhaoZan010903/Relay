#!/usr/bin/env python3
"""在固定版 SimulationCraft 的潜行者模块内安装、校验或卸载离线决策桥。"""

import argparse
import hashlib
import json
import re
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSIONS = ("v1", "v2", "v2-training", "v3")
REVISION = "852a46667bbc4603f6206cc5b7653189cd84f039"
ORIGINAL = "e698623439e32c79653e94fc4704532ac28f6f730887eec005ea9b09aff57a18"
EDITS = (
    (
        '#include "class_modules/apl/apl_rogue.hpp"',
        (
            '#include "class_modules/apl/apl_rogue.hpp"\n'
            '#include "relay/policy.hpp"\n'
            '#include "relay/schema.hpp"\n'
            "#include <charconv>\n"
            "#include <cstdlib>\n"
            "#include <random>"
        ),
    ),
    ("class rogue_t;", "class rogue_t;\nstruct relay_agent_t;"),
    (
        "  // Character Definition\n  void        init_spells() override;",
        """  std::unique_ptr<relay_agent_t> relay;
  action_t* select_action( const action_priority_list_t&, execute_type, const action_t* ) override;
  void datacollection_end() override;

  // Character Definition
  void        init_spells() override;""",
    ),
    (
        "void rogue_t::init_finished()\n{",
        '#include "relay/agent.inc"\n\nvoid rogue_t::init_finished()\n{',
    ),
    (
        "  player_t::init_finished();\n}",
        "  player_t::init_finished();\n  relay = relay_agent_t::make( *this );\n}",
    ),
    (
        "void rogue_t::combat_begin()\n{\n  player_t::combat_begin();",
        "void rogue_t::combat_begin()\n{\n  if ( relay ) relay->begin();\n  player_t::combat_begin();",
    ),
)
TARGET_EDITS = (
    (
        "void rogue_t::init_action_list()\n{",
        """void rogue_t::init_action_list()
{
  const auto add_bridge_retarget = [ this ] {
    const auto* mode = std::getenv( "RELAY_MODE" );
    if ( !mode || ( std::string_view( mode ) != "pure" && std::string_view( mode ) != "teacher" ) )
      return;
    if ( find_action_priority_list( "zz_relay_target" ) )
      throw std::runtime_error( "动作列表名 zz_relay_target 已被占用" );
    get_action_priority_list( "zz_relay_target" )->add_action( "retarget" );
  };
""",
    ),
    (
        "  if ( !action_list_str.empty() )\n  {\n    player_t::init_action_list();",
        "  if ( !action_list_str.empty() )\n  {\n    add_bridge_retarget();\n    player_t::init_action_list();",
    ),
    (
        "  use_default_action_list = true;\n\n  player_t::init_action_list();",
        "  use_default_action_list = true;\n\n  add_bridge_retarget();\n  player_t::init_action_list();",
    ),
)


def schema_header(path):
    schema = json.loads(path.read_text(encoding="utf8"))
    features = schema["features"]
    actions = schema["actions"]
    for names in (actions, features):
        if not names or len(set(names)) != len(names):
            raise ValueError("字段为空或有重复")
        if any(not re.fullmatch("[a-z][a-z0-9_]*", name) for name in names):
            raise ValueError("字段名只能包含小写 ASCII 字母、数字和下划线")
    split = 21 if schema.get("engine_version") == "v3" else 13
    if (
        len(features) > 512
        or len(actions) > 64
        or len(actions) <= split
        or actions[0] != "wait"
        or actions[split] != "default"
        or actions[:split] != schema["pure_actions"]
        or actions[split:] != schema["mixed_actions"]
    ):
        raise ValueError("输入维数或动作分区不匹配")
    raw = "\n".join(["features", *features, "actions", *actions]) + "\n"
    schema_id = zlib.crc32(raw.encode("utf8"))
    if schema_id != schema["schema_id"]:
        raise ValueError("schema_id 与字段顺序不符")
    body = [
        "#pragma once",
        "#include <array>",
        "#include <cstdint>",
        "#include <string_view>",
        "namespace relay_schema {",
        f"constexpr std::uint32_t id = {schema_id}u;",
        f"constexpr int actions = {len(actions)};",
        f"constexpr int features = {len(features)};",
        "enum action { " + ", ".join(f"a_{name}" for name in actions) + " };",
        "enum feature { " + ", ".join(f"f_{name}" for name in features) + " };",
        "constexpr std::array<std::string_view, actions> names = {",
        ", ".join(json.dumps(name) for name in actions),
        "};",
        "}",
        "",
    ]
    return "\n".join(body).encode("utf8")


def transform(text, reverse=False, version="v2"):
    targets = "add_bridge_retarget" in text if reverse else version == "v3"
    edits = EDITS + TARGET_EDITS if targets else EDITS
    for before, after in reversed(edits) if reverse else edits:
        old, new = (after, before) if reverse else (before, after)
        if text.count(old) != 1:
            raise ValueError(f"补丁锚点数量异常 {old!r}")
        text = text.replace(old, new)
    return text


def write_changed(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        output.write(content)
        tmp = Path(output.name)
    try:
        tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def schema_path(version):
    if version not in VERSIONS:
        raise ValueError(f"未知决策桥版本 {version}")
    if version in ("v1", "v3"):
        return HERE / "versions" / f"schema-{version}.json"
    return HERE / "schema.json"


def replace_once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"版本补丁锚点数量异常 {anchor!r}")
    return text.replace(anchor, replacement)


def training_source(text):
    def before(anchor, insertion):
        nonlocal text
        text = replace_once(text, anchor, insertion + "\n" + anchor)

    def after(anchor, insertion):
        nonlocal text
        text = replace_once(text, anchor, anchor + "\n" + insertion)

    before("  void bind_actions()", (HERE / "branch.inc").read_text(encoding="utf8"))
    after(
        '    const auto mode = env( "RELAY_MODE" );',
        '    if ( std::getenv( "RELAY_BRANCH_FILE" ) && mode != "pure" )\n'
        '      throw std::runtime_error( "训练分支仅适用于 RELAY_MODE=pure" );',
    )
    before(
        "    open( trace, trace_path );",
        "    load_branches( actor_path, trace_path, summary_path );",
    )
    before(
        r"      summary << '\n';",
        r'      summary << "\tinterventions\tintervention_ordinal\tintervention_base_action\tintervention_action";',
    )
    after(
        "    collecting = p.sim->iterations == 1 || p.sim->current_iteration >= 1;",
        "    branch_begin();",
    )
    before(
        "    const auto duration = p.composite_active_time().total_seconds();",
        "    if ( !branch_plan.empty() && intervention.ordinal < 0 )\n"
        '      throw std::runtime_error( "训练分支指定的决策序号未出现" );',
    )
    before(
        r"      summary << row << '\n';",
        "      field( intervention.ordinal >= 0 ? 1 : 0 );\n"
        "      field( intervention.ordinal );\n"
        "      field( intervention_base_action );\n"
        "      field( intervention.action );",
    )
    before(
        "        result = candidates( et )[ chosen ];",
        "        chosen = branch_choose( chosen, mask );",
    )
    return text


def target_source(text):
    targets = (HERE / "targets.inc").read_text(encoding="utf8")
    changes = (
        ("  void bind_actions()", targets + "\n  void bind_actions()"),
        (
            "    utility.internal_id =",
            "    bind_retarget();\n    utility.internal_id =",
        ),
        (
            "    counters = {};",
            (
                "    counters = {};\n"
                "    last_retarget = timespan_t::min();\n"
                "    last_retarget_gcd = std::numeric_limits<std::size_t>::max();"
            ),
        ),
        (
            "    const auto skills = legal_skills( et );",
            "    const auto skills = legal_skills( et ) | target_mask( et );",
        ),
        (
            "    for ( int i = 1; i < a_default; ++i )",
            "    for ( int i = 1; i < a_target_1; ++i )",
        ),
        ("    return x;", "    target_state( x, skills );\n    return x;"),
        (
            "        result = candidates( et )[ chosen ];",
            "        result = chosen >= relay_schema::a_target_1 ? target_action( chosen ) : candidates( et )[ chosen ];",
        ),
    )
    for before, after in changes:
        text = replace_once(text, before, after)
    skills_loop = "    for ( int i = 1; i < relay_schema::a_default; ++i )"
    if text.count(skills_loop) != 2:
        raise ValueError("技能枚举补丁锚点数量异常")
    return text.replace(skills_loop, skills_loop.replace("a_default", "a_target_1"))


def overlay(version):
    header = schema_header(schema_path(version))
    agent = (HERE / "agent.inc").read_text(encoding="utf8")
    if version == "v1":
        agent = replace_once(
            agent,
            "cooldown_t::cooldown_duration( cd ).total_seconds()",
            "cd->duration.total_seconds()",
        )
    elif version == "v2-training":
        header += b"#include <filesystem>\n"
        agent = training_source(agent)
    elif version == "v3":
        agent = target_source(agent)
    return {
        "policy.hpp": (HERE.parent / "combat_ai" / "policy.hpp").read_bytes(),
        "schema.hpp": header,
        "agent.inc": agent.encode("utf8"),
    }


def install(src, check=False, remove=False, version="v2"):
    folder = src / "engine" / "class_modules"
    cpp = folder / "sc_rogue.cpp"
    if any(p.is_symlink() for p in (src / "engine", folder, cpp, folder / "relay")):
        raise ValueError("模块或补丁目录使用符号链接，未写入")
    data = cpp.read_bytes()
    content = data.decode("utf8")
    patched = '#include "relay/agent.inc"' in content
    original = transform(content, reverse=True) if patched else content
    if hashlib.sha256(original.encode("utf8")).hexdigest() != ORIGINAL:
        raise ValueError(f"sc_rogue.cpp 与固定版本 {REVISION} 不符，未写入")
    files = {folder / "relay" / name: data for name, data in overlay(version).items()}
    files[cpp] = transform(original, version=version).encode("utf8")
    if any(p.is_symlink() for p in files):
        raise ValueError("补丁文件使用符号链接，未写入")
    if check:
        for path, expected in files.items():
            if not path.exists() or path.read_bytes() != expected:
                raise ValueError(f"尚未安装或需更新 {path}")
        return

    def known_file(path):
        content = path.read_bytes()
        return content == files[path] or any(
            content == overlay(v)[path.name] for v in VERSIONS if v != version
        )

    if remove:
        if patched:
            write_changed(cpp, original.encode("utf8"))
            for path in files:
                if path != cpp and path.exists() and known_file(path):
                    path.unlink()
        return
    for path in files:
        if path != cpp and path.exists() and not known_file(path):
            raise ValueError(f"决策桥文件含本地改动，未覆盖 {path}")
    for path, expected in files.items():
        write_changed(path, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "src", type=Path, nargs="?", default=HERE.parent / "build" / "relay-simc-src"
    )
    parser.add_argument(
        "--version", choices=VERSIONS, default="v2", help="选择已固定的决策桥版本"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="检查安装内容是否一致")
    mode.add_argument("--remove", action="store_true", help="恢复原版 sc_rogue.cpp")
    args = parser.parse_args()
    try:
        install(args.src, args.check, args.remove, args.version)
    except (OSError, ValueError, IndexError, KeyError) as exc:
        parser.error(str(exc))
    print("决策桥已" + ("校验" if args.check else "卸载" if args.remove else "安装"))


if __name__ == "__main__":
    main()
