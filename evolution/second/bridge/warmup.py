"""Evaluate native batching effects and the cost of isolating mid-fight takeovers."""

from dataclasses import replace

import numpy as np

from .engine import DEST, Pool, Task, check, digest, save
from .parity import OUTPUT, PANEL, reference


def run():
    rows = []
    with Pool(DEST, 1, workspace=DEST) as pool:
        for j, key in enumerate(
            ("death_knight_unholy", "hunter_beast_mastery", "mage_fire", "warrior_fury")
        ):
            d = PANEL / key
            off = Task("core", d / "H0-base.simc", 1, 90, 30_853_000_000 + 100 * j, 15, mode="off")
            base = pool.call(off)
            check(np.array_equal(base.score, reference(off)), "archive native mismatch")
            pure = replace(off, mode="pure", actor=d / "initial.rly")
            greedy = pool.call(pure)
            n = 8
            prefix = pool.call(replace(off, takeover=25, count=n))
            suffix = pool.call(replace(pure, takeover=25, count=n))
            separate = np.array(
                [pool.call(replace(off, count=1, base=off.base + 2 * i)).score[0] for i in range(n)]
            )
            separate_pure = np.array(
                [pool.call(replace(pure, count=1, base=pure.base + 2 * i)).score[0] for i in range(n)]
            )
            check(np.array_equal(prefix.score, separate), "observed vs uninstrumented native mismatch")
            for k in ("prefix_calls", "prefix_damage", "takeover_time", "prefix_potion_used"):
                check(np.array_equal(prefix.metrics[k], suffix.metrics[k]), "prefix mismatch " + k)
            row = {
                "key": key,
                "count": n,
                "batch_count": off.count,
                "stride": 2,
                "seed": off.base,
                "native_matches_archive": True,
                "prefix_matches_uninstrumented": True,
                "prefix_equal": True,
                "batch_vs_single_native_changed": int((separate != base.score[::2]).sum()),
                "batch_vs_single_pure_changed": int((separate_pure != greedy.score[::2]).sum()),
                "cpu_off": base.cpu,
                "cpu_pure": greedy.cpu,
                "cpu_prefix": prefix.cpu,
                "cpu_suffix": suffix.cpu,
                "cpu_multiplier": (prefix.cpu + suffix.cpu) / (base.cpu + greedy.cpu) * off.count / n,
            }
            rows.append(row)
            print(row, flush=True)
    save(OUTPUT / "warmup.json", {"binary": digest(DEST / "simc-core"), "rows": rows})


if __name__ == "__main__":
    run()
