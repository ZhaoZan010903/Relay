"""Check native totals and post-wave handoffs on each engine using smoke seeds."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np

from . import engine
from .engine import DEST, Pool, Task, check, digest, read, save
from .parity import OUTPUT, PANEL, same

SPECS = ("hunter_beast_mastery", "druid_balance", "rogue_subtlety", "evoker_augmentation")
WAVES = ((15, 18, 2), (54, 22, 3))


def run():
    roster = read(PANEL / "roster.json")["specs"]
    rows = []
    deltas = []
    parse = engine.parse

    def audit(folder, task, cpu, lag):
        result = parse(folder, task, cpu, lag)
        if task.mode != "off" or task.takeover:
            paired = np.loadtxt(folder / "paired.tsv", ndmin=2)
            summary = np.loadtxt(folder / "summary.tsv", skiprows=1, usecols=range(5), ndmin=2)
            delta = np.abs(paired - summary)
            check(np.all(delta[:, :3] == 0), "seed, time or iteration")
            check(np.all(delta[:, 3] < 1e-4), "raw damage mismatch")
            deltas.extend(delta[:, 3:].tolist())
        return result

    with patch.object(engine, "parse", audit), Pool(DEST, 1, workspace=DEST) as pool:
        for n, key in enumerate(SPECS):
            g = roster[key]["group"]
            folder = PANEL / key
            actor = folder / "initial.rly"
            if not actor.exists():
                actor = DEST / (key + ".smoke.rly")
            width = len(read(folder / "schema.json")["features"])
            for i, waves in enumerate(((), WAVES)):
                deltas.clear()
                t = Task(
                    g,
                    folder / "H0-base.simc",
                    2,
                    90,
                    30_854_000_000 + n * 100 + i * 10,
                    2,
                    actor,
                    width=width,
                    lag_ms=45,
                    lust=45,
                    potion=False,
                    natural=True,
                    waves=waves,
                )
                native = replace(t, actor=None, mode="off")
                off = pool.call(native)
                teacher = pool.call(replace(native, mode="teacher", record="full_learn"))
                check(same(off, teacher), "teacher vs native " + key)
                pure = pool.call(t)
                if waves:
                    check(set(np.unique(teacher.steps["z"][:, 5])) == {2, 4, 5}, "wave population " + key)
                    check(np.all(teacher.metrics["wave_damage"] > 0), "no wave damage " + key)
                cut = pool.call(replace(t, takeover=80))
                ref = pool.call(replace(native, takeover=80))
                scores = [
                    pool.call(replace(native, base=t.base + 2 * j, count=1)).score[0] for j in range(t.count)
                ]
                check(np.array_equal(ref.score, scores), "reference changed " + key)
                for field in ("takeover_time", "prefix_calls", "prefix_damage", "prefix_potion_used"):
                    check(np.array_equal(cut.metrics[field], ref.metrics[field]), "prefix " + key + field)
                prefix = cut.metrics["prefix_damage"]
                check(
                    np.all((prefix > 0) & (prefix <= np.minimum(ref.score, cut.score) * t.seconds + 0.01)),
                    "prefix range " + key,
                )
                row = {
                    "group": g,
                    "key": key,
                    "binary": digest(DEST / ("simc-" + g)),
                    "waves": waves,
                    "base": t.base,
                    "native": off.score.tolist(),
                    "pure": pure.score.tolist(),
                    "prefix": prefix.tolist(),
                    "cut_native": ref.score.tolist(),
                    "cut_pure": cut.score.tolist(),
                    "teacher_wave_damage": teacher.metrics["wave_damage"].tolist(),
                }
                check(len(deltas) == 4 * t.count, "not all summaries audited")
                row.update(
                    pairs=len(deltas),
                    max_damage_delta=max(r[0] for r in deltas),
                    max_dps_delta=max(r[1] for r in deltas),
                )
                print(row, flush=True)
                rows.append(row)
    save(OUTPUT / "scoring.json", rows)


if __name__ == "__main__":
    run()
