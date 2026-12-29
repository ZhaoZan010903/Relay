#!/usr/bin/env python3
"""离线安装通用决策桥。第二版额外隔离只读探测期间的增益查询统计。"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import schema, team_overlay
else:
    import schema
    import team_overlay

HERE = Path(__file__).resolve().parent
ORIGINAL = "af6419eebe764b9e3f125bb671d7f27d5255c6fe2a9d384719e15f979bf297e3"
BUFF_ORIGINAL = "c67c5ca6ed17b933dd5ff7e7b1d76d432d7e84c6c12ca8e27ee08f3a56fed8f4"
BUFF_MARKER = "namespace relay_generic { thread_local bool observing = false; }"
BUFF_EDITS = (
    ("int buff_t::stack()\n{", BUFF_MARKER + "\n\nint buff_t::stack()\n{"),
    (
        "if ( last_benefite_update != sim->current_time() )",
        "if ( !relay_generic::observing && last_benefite_update != sim->current_time() )",
    ),
)
MARKER = '#include "relay_generic/agent.inc"'
EDITS = (
    (
        "#include <utility>\n\nnamespace",
        "#include <utility>\n" + MARKER + "\n\nnamespace",
    ),
    (
        "player_t::~player_t() = default;",
        "player_t::~player_t() { relay_generic::release( *this ); }",
    ),
    (
        "  std::string modify_action_options;",
        "  relay_generic::prepare_targets( *this );\n  std::string modify_action_options;",
    ),
    (
        "\n}\n\nvoid player_t::add_precombat_buff_state(",
        "\n  relay_generic::attach( *this );\n}\n\nvoid player_t::add_precombat_buff_state(",
    ),
    (
        "void player_t::combat_begin()\n{",
        "void player_t::combat_begin()\n{\n  if ( auto* a = relay_generic::get( *this ) ) a->begin();",
    ),
    (
        "\n}\n\n// player_t::merge ",
        "\n  if ( auto* a = relay_generic::get( *this ) ) a->end();\n}\n\n// player_t::merge ",
    ),
    (
        "  // Mark this action list as visited with the APL internal id",
        (
            "  if ( auto* a = relay_generic::get( *this ); a && !a->inside )\n"
            "    return a->select( list, et, context );\n"
            "  // Mark this action list as visited with the APL internal id"
        ),
    ),
)


def transform(text, reverse=False, edits=EDITS):
    for before, after in reversed(edits) if reverse else edits:
        anchor, replacement = (after, before) if reverse else (before, after)
        if text.count(anchor) != 1:
            raise ValueError(f"补丁锚点数量异常 {anchor!r}")
        text = text.replace(anchor, replacement)
    return text


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(content)
        tmp = Path(stream.name)
    try:
        tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def install(
    src,
    *,
    check=False,
    remove=False,
    schemas=None,
    version="v1",
    extra_dir=None,
    team_dir=None,
):
    if version not in schema.VERSIONS:
        raise ValueError("通用决策桥版本无效")
    base = src / "engine" / "player"
    player = base / "player.cpp"
    buff = src / "engine/buff/buff.cpp"
    folder = base / "relay_generic"
    index = folder / "generated.json"
    parts = ("agent.inc", "io.inc", "control.inc", "state.inc")
    paths = {name: folder / name for name in (*parts, "policy.hpp", "schema.hpp")}
    if any(
        p.is_symlink()
        for p in (
            src / "engine",
            base,
            player,
            buff.parent,
            buff,
            folder,
            index,
            *paths.values(),
        )
    ):
        raise ValueError("通用决策桥的目标包含符号链接，未写入")
    source = player.read_text(encoding="utf8")
    original = transform(source, True) if MARKER in source else source
    if digest(original.encode()) != ORIGINAL:
        raise ValueError("player.cpp 与固定版 852a466 不符，未写入")
    buff_text = buff.read_text(encoding="utf8") if buff.exists() else ""
    has_buff_patch = BUFF_MARKER in buff_text
    buff_raw = transform(buff_text, True, BUFF_EDITS) if has_buff_patch else buff_text
    if (has_buff_patch or (version != "v1" and not remove)) and digest(
        buff_raw.encode()
    ) != BUFF_ORIGINAL:
        raise ValueError("buff.cpp 与固定版 852a466 不符，未写入")
    known = json.loads(index.read_text(encoding="utf8")) if index.exists() else {}
    for name, path in paths.items():
        if path.exists() and digest(path.read_bytes()) != known.get(name):
            raise ValueError(f"补丁文件含本地修改，未覆盖 {path}")
    if remove:
        write(player, original.encode())
        if has_buff_patch:
            write(buff, buff_raw.encode())
        for path in (*paths.values(), index):
            path.unlink(missing_ok=True)
        return
    rogue = src / "engine/class_modules/sc_rogue.cpp"
    if rogue.exists() and '#include "relay/agent.inc"' in rogue.read_text(
        encoding="utf8"
    ):
        raise ValueError("通用版需使用未安装专用潜行者决策桥的独立源码副本")
    items = schema.catalog(src / "profiles", version, extra_dir, team_dir)

    def content(name):
        if team_dir is not None:
            return team_overlay.render(name, transform, version)
        if version in ("v4", "v4.1", "v4.2", "v4.3", "v4.4") and name in (
            "state.inc",
            "agent.inc",
        ):
            if name == "agent.inc":
                anchor = "  unsigned channel_options = 0;"
                added = anchor + "\n  std::vector<float> talents;"
                if version in ("v4.2", "v4.3", "v4.4"):
                    added += "\n  std::array<buff_t*, 7> beast_buffs{};"
                body = transform(
                    (HERE / name).read_text(encoding="utf8"), edits=((anchor, added),)
                )
                if version in ("v4.3", "v4.4"):
                    body = transform(
                        body,
                        edits=(
                            (
                                "  std::vector<const buff_t*> player_buffs;",
                                (
                                    "  std::vector<buff_t*> player_buffs;\n"
                                    "  buff_t* feral_clearcasting = nullptr;"
                                ),
                            ),
                        ),
                    )
                if version == "v4.4":
                    anchor = "  unsigned channel_options = 0;"
                    members = (
                        (HERE / "devourer_members.inc")
                        .read_text(encoding="utf8")
                        .rstrip()
                    )
                    body = transform(body, edits=((anchor, anchor + "\n" + members),))
                anchor = "      bind();"
                added = (
                    anchor
                    + "\n"
                    + (HERE / "traits.inc").read_text(encoding="utf8").rstrip()
                )
                if version in ("v4.2", "v4.3", "v4.4"):
                    added += (
                        "\n"
                        + (HERE / "beast_bind.inc").read_text(encoding="utf8").rstrip()
                    )
                if version in ("v4.3", "v4.4"):
                    added += (
                        '\n      if ( spec.name == "druid_feral" )\n'
                        '        feral_clearcasting = buff_t::find( &p, "clearcasting_cat" );'
                    )
                if version == "v4.4":
                    added += (
                        "\n"
                        + (HERE / "devourer_bind.inc")
                        .read_text(encoding="utf8")
                        .rstrip()
                    )
            else:
                body = (HERE / name).read_text(encoding="utf8")
                anchor = "    if ( pos != spec.width )"
                added = (HERE / "talent_state.inc").read_text(
                    encoding="utf8"
                ).rstrip() + "\n"
                if version in ("v4.1", "v4.2", "v4.3", "v4.4"):
                    added += (HERE / "outlaw.inc").read_text(
                        encoding="utf8"
                    ).rstrip() + "\n"
                if version in ("v4.2", "v4.3", "v4.4"):
                    added += (HERE / "beast.inc").read_text(
                        encoding="utf8"
                    ).rstrip() + "\n"
                if version in ("v4.3", "v4.4"):
                    added += (HERE / "react.inc").read_text(
                        encoding="utf8"
                    ).rstrip() + "\n"
                if version == "v4.4":
                    added += (HERE / "devourer_state.inc").read_text(
                        encoding="utf8"
                    ).rstrip() + "\n"
                added += anchor
            return transform(body, edits=((anchor, added),)).encode()
        if extra_dir is not None and name in ("agent.inc", "control.inc"):
            # 仅扩展实验版，固定版的源文件与哈希保持原样。
            if name == "control.inc":
                anchor = "    return line.substr( 0, line.find( ',' ) );"
                added = (HERE / "extra.inc").read_text(encoding="utf8").rstrip()
            else:
                anchor = "if ( action->name_str == spec.actions[ i ] )"
                added = (
                    "if ( action->name_str == spec.actions[ i ] ||\n"
                    "               ( p.specialization() == EVOKER_DEVASTATION && id_for( action ) == static_cast<int>( i ) ) )"
                )
            original = (HERE / name).read_text(encoding="utf8")
            return transform(original, edits=((anchor, added),)).encode()
        if version != "v3" and name == "state.inc":
            return (HERE / "versions" / "v2.1" / name).read_bytes()
        if version == "v2.1" and name == "agent.inc":
            return (HERE / "versions" / "v2.1" / name).read_bytes()
        if version == "v1" and name != "state.inc":
            return (HERE / "versions" / "v1" / name).read_bytes()
        if version == "v2" and name != "state.inc":
            return (HERE / "versions" / "v2" / name).read_bytes()
        return (HERE / name).read_bytes()

    if version in ("v4.2", "v4.3", "v4.4"):
        if not __package__:
            sys.path.insert(0, str(HERE.parents[1]))
        from engine_bridge.offline.generate import optimized

        policy = optimized().encode("utf8")
    else:
        policy = (HERE.parents[1] / "combat_ai/policy.hpp").read_bytes()
    files = {
        **{paths[name]: content(name) for name in parts},
        paths["policy.hpp"]: policy,
        paths["schema.hpp"]: schema.cpp_header(items),
    }
    hashes = {p.name: digest(content) for p, content in files.items()}
    files[index] = (json.dumps(hashes, indent=2, sort_keys=True) + "\n").encode()
    files[player] = transform(original).encode()
    if version != "v1":
        files[buff] = transform(buff_raw, edits=BUFF_EDITS).encode()
    elif has_buff_patch:
        files[buff] = buff_raw.encode()
    if check:
        for path, content in files.items():
            if not path.exists() or path.read_bytes() != content:
                raise ValueError(f"未安装或需要更新 {path}")
        return
    if schemas is not None:
        schema.write_catalog(items, schemas)
    for path, content in files.items():
        write(path, content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--version", choices=schema.VERSIONS, default="v1")
    parser.add_argument("--extra-dir", type=Path, help="追加核准的第三版补充实验配置")
    parser.add_argument("--team-dir", type=Path, help="仅安装增辉五人团队实验程序")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--remove", action="store_true")
    group.add_argument("--schemas", type=Path, help="同时将模型字段清单导出到新目录")
    args = parser.parse_args()
    try:
        install(
            args.src,
            check=args.check,
            remove=args.remove,
            schemas=args.schemas,
            version=args.version,
            extra_dir=args.extra_dir,
            team_dir=args.team_dir,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        "通用决策桥已" + ("校验" if args.check else "卸载" if args.remove else "安装")
    )


if __name__ == "__main__":
    main()
