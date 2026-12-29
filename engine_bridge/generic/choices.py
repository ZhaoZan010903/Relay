#!/usr/bin/env python3
"""列出固定版 G0 天赋导出串中选中的节点和同节点的其他选择。仅解析公开配置。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

CLASSES = (
    "",
    "warrior",
    "paladin",
    "hunter",
    "rogue",
    "priest",
    "death_knight",
    "shaman",
    "mage",
    "warlock",
    "monk",
    "druid",
    "demon_hunter",
    "evoker",
)
BASE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def table(src):
    lines = (
        (src / "engine/dbc/generated/trait_data.inc")
        .read_text(encoding="utf8")
        .splitlines()
    )
    result = defaultdict(lambda: defaultdict(list))
    for line in lines[2:]:
        if not line.startswith("  {"):
            break
        r = json.loads(line.strip().rstrip(",").replace("{", "[").replace("}", "]"))
        (
            tree,
            cls,
            entry,
            node,
            rank,
            _,
            _,
            spell,
            _,
            _,
            _,
            _,
            _,
            name,
            specs,
            _,
            hero,
            kind,
        ) = r
        entries = result[CLASSES[cls]][node]
        entries.append(
            {
                "tree": tree,
                "entry": entry,
                "node": node,
                "max_rank": rank,
                "name": name,
                "spell": spell,
                "specs": [n for n in specs if n],
                "hero": hero,
                "kind": kind,
                "choice_index": len(entries),
            }
        )
    return result


def inspect(nodes, text):
    bits = [(BASE.index(char) >> i) & 1 for char in text for i in range(6)]
    cursor = 0

    def read(n):
        nonlocal cursor
        v = sum(bits[cursor + i] << i for i in range(n))
        cursor += n
        return v

    if read(8) != 2:
        raise ValueError("需要第二版天赋导出格式")
    spec_id = read(16)
    read(128)
    records = []
    for node, entries in sorted(nodes.items()):
        if not read(1):
            continue
        choice = 0
        choice_bit = None
        rank = (
            sum(e["max_rank"] for e in entries)
            if entries[0]["kind"] == 1
            else entries[0]["max_rank"]
        )
        purchased = read(1)
        if not purchased:
            rank = 1
        else:
            if read(1):
                rank = read(6)
            if read(1):
                choice_bit = cursor
                choice = read(2)
        selected = entries if entries[0]["kind"] == 1 else [entries[choice]]
        for item in selected:
            if rank <= 0:
                break
            allocated = min(rank, item["max_rank"])
            rank -= allocated
            replace = []
            if item["kind"] == 2 and choice_bit is not None:
                replace = [
                    o
                    for o in entries
                    if o["entry"] != item["entry"]
                    and o["max_rank"] >= allocated
                    and (
                        not o["specs"]
                        or spec_id in o["specs"]
                        or o["tree"] == 3
                        and item["hero"] == o["hero"]
                    )
                ]
            records.append(
                {
                    **item,
                    "rank": allocated,
                    "choice_bit": choice_bit,
                    "purchased": bool(purchased),
                    "alternatives": replace,
                }
            )
    return {"spec_id": spec_id, "entries": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("src", "roster", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--spec", action="append", required=True)
    args = p.parse_args()
    db = table(args.src)
    args.out.mkdir(exist_ok=False)
    for name in args.spec:
        config = json.loads((args.roster / name / "spec.json").read_bytes())
        role = next(k for k in db if name.startswith(k + "_"))
        obj = inspect(db[role], config["talents"][0])
        print(
            name,
            len(obj["entries"]),
            sum(bool(e["alternatives"]) for e in obj["entries"]),
        )
        (args.out / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
