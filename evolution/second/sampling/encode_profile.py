"""Encode a single local SimC actor against the frozen 656-column schema."""

import argparse
import hashlib
import re
import tempfile
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np

from evolution.arena.profiles import check, read, select_tree
from rotation_lab.scenarios import GEAR_SLOTS, plain_fields

from .build_probe import ENGINE, REV, ROOT, WORK, sha
from .common import fingerprint, write
from .features import encode
from .generate import actions, checks
from .probe import ATTRS, RATINGS, probe
from .talents import CLASSES, DB, active, omnium

PACK = WORK / "pack"
ACTORS = {c.replace("_", ""): c for c in CLASSES}
OVERRIDES = {"gear_" + s for s in (*ATTRS, *RATINGS)}
SLOTS = {
    "head": (1,),
    "neck": (2,),
    "shoulders": (3,),
    "back": (16,),
    "chest": (5, 20),
    "wrists": (9,),
    "hands": (10,),
    "waist": (6,),
    "legs": (7,),
    "feet": (8,),
    "finger1": (11,),
    "finger2": (11,),
    "trinket1": (12,),
    "trinket2": (12,),
    "main_hand": (13, 15, 17, 21, 25, 26),
    "off_hand": (13, 14, 22, 23),
}
TOKEN = r"[A-Za-z0-9_]{1,128}"
ENCHANT = rf"(?:main_hand|off_hand):{TOKEN}(?:,if=!talent\.flametongue_weapon)?"
FIELDS = {
    "source": "default",
    "item_db_source": "local",
    "spec": TOKEN,
    "level": "90",
    "race": TOKEN,
    "role": "attack|spell",
    "position": "back|ranged_back|front|ranged_front",
    "talents": r"[a-zA-Z0-9+/]{26,1024}",
    "omnium_talents": rf"{TOKEN}(?::1)?(?:/{TOKEN}(?::1)?){{0,15}}",
    "temporary_enchant": rf"disabled|{ENCHANT}(?:/{ENCHANT})?",
    "timeofday": "day|night",
    "warlock.soul_shards": "[0-5]",
    "warlock.default_pet": TOKEN,
    "override.bloodlust": "0",
    **{s: TOKEN for s in ("potion", "food", "flask", "augmentation")},
    **{s: r"[0-9]{1,6}" for s in OVERRIDES},
}
NUMBER = r"[0-9]{1,9}"
ITEM_OPTIONS = {
    "id": NUMBER,
    "ilevel": r"[1-9][0-9]{0,2}",
    "enchant_id": NUMBER,
    "content_tuning": NUMBER,
    "redirected_base_stats": NUMBER,
    "embellishment": TOKEN,
    **{
        s: rf"{NUMBER}(?:/{NUMBER}){{0,31}}"
        for s in ("gem_id", "bonus_id", "crafted_stats", "gem_bonus_id")
    },
}


def local(path):
    p = Path(path)
    check(".." not in p.parts, "禁止父目录引用")
    p = p.resolve()
    check(p.is_relative_to(ROOT), "路径必须在项目内")
    return p


@lru_cache(maxsize=1)
def catalog():
    items = {}
    with (ENGINE / "dbc/generated/item_data.inc").open() as f:
        for line in f:
            match = re.match(r'^  \{ "(?:[^"\\]|\\.)*",\s+(\d+), (.*)', line)
            if match:
                fields = match[2].split(", ", 18)
                items[int(match[1])] = tuple(int(fields[i], 0) for i in (4, 8, 17))
    return items


def item_id(slot, value):
    name, *parts = value.split(",")
    check(re.fullmatch(r"[A-Za-z0-9_]{0,180}", name), slot)
    options = {}
    for part in parts:
        k, _, v = part.partition("=")
        check(k in ITEM_OPTIONS and k not in options and re.fullmatch(ITEM_OPTIONS[k], v), (slot, k))
        options[k] = v
    check("id" in options, (slot, "需要本地物品 ID"))
    return int(options["id"])


def sanitize(text, fixed_team):
    fields = {}
    apl = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        check(sep and v and k not in fields, "只接受每行唯一的显式赋值")
        if k.startswith("actions"):
            apl.append(line)
            continue
        if k in ACTORS:
            check(
                not fields and re.fullmatch(r'"[\w -]{1,100}"|[\w-]{1,100}', v),
                "仅允许单个角色，角色行须在最前",
            )
        elif k in SLOTS:
            item_id(k, v)
        else:
            check(k in FIELDS and re.fullmatch(FIELDS[k], v), f"不支持的选项或值 {k[:60]}")
        fields[k] = v
    actor = next(iter(fields), None)
    check(
        actor in ACTORS and {"race", "spec", "level", "talents"} <= fields.keys(),
        "缺少角色、种族、专精、等级或天赋",
    )
    cls = ACTORS[actor]
    key = cls + "_" + fields["spec"]
    spec = read(PACK / "roster.json")["specs"].get(key)
    check(spec and spec["supported"], "只支持本版本 27 个输出专精")
    check(fixed_team == (spec["players"] == 5), "仅增辉必须显式指定 --fixed-team，加载四名固定队友")
    check(cls == "warlock" or not any(k.startswith("warlock.") for k in fields), "职业选项不匹配")
    fields.pop("item_db_source", None)
    fields["override.bloodlust"] = "0"
    baseline = (PACK / "train" / key / "train_000.simc").read_text()
    check(not apl or apl == actions(baseline), "请省略动作列表或使用对应专精的完整原版 APL")
    fields.setdefault("role", plain_fields(baseline)["role"])
    check(fields["role"] == plain_fields(baseline)["role"], "角色职责不匹配")
    check(set(GEAR_SLOTS) - {"off_hand"} <= fields.keys(), "需要完整装备，副手可省略")
    inventory = {}
    for slot in SLOTS.keys() & fields.keys():
        identity = item_id(slot, fields[slot])
        check(identity in catalog(), (slot, "物品不在本地 DBC"))
        level, inv, mask = catalog()[identity]
        check(level <= 90 and mask & (1 << CLASSES.index(cls)), (slot, "物品职业或等级不符"))
        check(
            inv in SLOTS[slot] or (inv == 17 and slot == "off_hand" and key == "warrior_fury"),
            (slot, "物品栏不符"),
        )
        inventory[slot] = inv
    check(
        "off_hand" not in inventory
        or key == "warrior_fury"
        or inventory["main_hand"] not in (15, 17, 26),
        "双手武器不能并用副手",
    )
    packet = fields["talents"]
    hero = select_tree(DB[cls], packet)
    check(hero in {h["id"] for h in spec["heroes"]}, "无效英雄选择")
    active(key, packet, hero)
    actor_text = "\n".join(
        [
            f"{actor}={fields.pop(actor)}",
            "item_db_source=local",
            *(f"{k}={v}" for k, v in fields.items()),
            *actions(baseline),
            "",
        ]
    )
    return key, spec, hero, actor_text


@contextmanager
def batch_converter():
    """Reuse one local DBC process. Run the same validation as the single-profile path."""
    binary = WORK / "inspect"
    before = sha(binary)
    with probe() as inspect:

        def encode_one(profile, out, *, fixed_team=False):
            return _convert(profile, out, fixed_team=fixed_team, inspector=inspect, receipt=before)

        yield encode_one
    check(sha(binary) == before, "批量转换期间仿真引擎发生变化")


def convert(profile, out, *, fixed_team=False):
    return _convert(profile, out, fixed_team=fixed_team)


def _convert(profile, out, *, fixed_team=False, inspector=None, receipt=None):
    profile = local(profile)
    out = local(out)
    check(
        profile.is_file() and profile.suffix == ".simc" and profile.stat().st_size <= 524288,
        "需要项目内的 .simc 文件，最大 512 KiB",
    )
    check(not out.exists() and not out.is_relative_to(PACK), "请指定一个新的输出目录，禁止写入冻结面板")
    raw = profile.read_bytes()
    key, spec, hero, text = sanitize(raw.decode("utf-8-sig"), fixed_team)
    runes = omnium(text)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp) / "bundle"
        folder = stage / key
        folder.mkdir(parents=True)
        path = folder / "actor.simc"
        path.write_text(text)
        for name, expected in spec["allies"].items():
            check(Path(name).name == name and name.endswith(".simc"), "队友文件名不合法")
            ally = folder / name
            ally.write_bytes((PACK / "train" / key / name).read_bytes())
            check(sha(ally) == expected, "队友文件已变更")
        with probe() if inspector is None else nullcontext(inspector) as inspect:
            data = inspect(path)
        ilvl = checks(key, hero, text, data, 0, "local")
        overrides = {k[5:]: int(v) for k, v in plain_fields(text).items() if k in OVERRIDES}
        check(all(data["gear"][s] == v for s, v in overrides.items()), "装备预算与 SimC 回读不符")
        row = dict(**data, hero_id=hero, omnium=runes, ilvl=ilvl, overrides=overrides)
        values, contract = encode(key, row)
        schema = read(PACK / "schema.json")
        check(
            schema["source"] == REV
            and all(schema[k] == v for k, v in contract.items())
            and len(values) == 656,
            "特征契约已改变",
        )
        target = folder / "static.f32"
        target.write_bytes(np.asarray(values, dtype="<f4").tobytes())
        meta = dict(
            **row,
            spec=key,
            group=spec["group"],
            metric=spec["metric"],
            allies=spec["allies"],
            source_sha256=hashlib.sha256(raw).hexdigest(),
            profile_sha256=sha(path),
            schema_sha256=sha(PACK / "schema.json"),
            static_sha256=sha(target),
            probe_sha256=receipt or sha(WORK / "inspect"),
            width=656,
            dtype="<f4",
            game=schema["game"],
            talent_sha256=fingerprint({str(k): v for k, v in data["ranks"].items()}),
            gear_sha256=fingerprint([data["items"], data["gear"], data["sets"], data["effects"]]),
        )
        write(folder / "metadata.json", meta)
        out.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(out)
        return out / key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="项目内尚不存在的输出目录")
    parser.add_argument("--fixed-team", action="store_true", help="增辉必选，使用冻结的 4 名队友")
    args = parser.parse_args()
    try:
        print(convert(args.profile, args.out, fixed_team=args.fixed_team))
    except (ValueError, RuntimeError, OSError, IndexError, KeyError) as error:
        parser.error(str(error))
