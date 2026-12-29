"""Single-threaded SimC launcher and typed static-only receipt reader."""

import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .build_probe import WORK

ATTRS = ("strength", "agility", "intellect")
RATINGS = ("crit_rating", "haste_rating", "mastery_rating", "versatility_rating")
STATS = (*ATTRS, "stamina", *RATINGS, "armor", "attack_power", "spell_power")
EFFECT = (
    "spell",
    "type",
    "source",
    "custom",
    "stat_buff",
    "execute",
    "buff",
    "cooldown",
    "duration",
    "rppm",
    "chance",
    "max_stacks",
)


def result(file):
    data = {"heroes": [], "ranks": {}, "items": {}, "effects": [], "sets": [], "weapons": []}
    for line in file.read_text().splitlines():
        key, *v = line.split()
        if key == "actor":
            data.update(sid=int(v[0]), level=int(v[1]), players=int(v[2]), talents=v[3])
        elif key == "hero":
            data["heroes"].append(int(v[0]))
        elif key == "trait":
            data["ranks"][int(v[0])] = int(v[1])
        elif key == "item":
            data["items"][v[0]] = dict(zip(("id", "ilevel", "set_id"), map(int, v[1:]), strict=True))
        elif key == "effect":
            data["effects"].append(dict(slot=v[0], **dict(zip(EFFECT, map(float, v[1:]), strict=True))))
        elif key == "set":
            data["sets"].append(
                {"id": int(v[0]), "pieces": int(v[1]), "spell": int(v[2]), "tier": v[3]}
            )
        elif key == "weapon":
            data["weapons"].append({"type": int(v[0]), "dps": float(v[1]), "speed": float(v[2])})
        elif key in ("gear", "initial"):
            data[key] = dict(zip(STATS, map(float, v), strict=True))
        else:
            raise ValueError(line)
    return data


@contextmanager
def probe():
    with tempfile.TemporaryDirectory(dir=WORK) as folder, (Path(folder) / "warnings").open("w+") as log:
        process = subprocess.Popen(
            [WORK / "inspect"],
            cwd=folder,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env={"PATH": os.defpath, "LANG": "C"},
        )

        def run(file):
            pos = log.seek(0, 2)
            print(file.resolve(), file=process.stdin, flush=True)
            rc = process.stdout.readline().strip()
            log.seek(pos)
            warnings = log.read().splitlines()
            if rc != "0":
                raise RuntimeError((file, rc, warnings[-6:]))
            return dict(result(Path(folder) / "result.tsv"), warnings=warnings)

        try:
            yield run
        finally:
            process.stdin.close()
            process.wait(timeout=30)
            process.stdout.close()
