"""Cross-spec training smoke on training-only configurations, no weights exported to production."""

from __future__ import annotations
from pathlib import Path
from dataclasses import replace
import argparse, tempfile
import torch
import numpy as np
from evolution.arena import learn as foundation
from ..design import digest, read, save, check, atomic
from ..bridge.engine import Pool, Task
from ..learner import fit_specialists, initialize, Episode
from ..training import learnable
from ..evaluation import check_prefix
from ..design import Scene


def verify(pack, panel, bin_dir, out, *, device="cpu", subset=()):
    accel = foundation.setup(device)
    data = read(pack / "train/manifest.json")
    roster = read(panel / "roster.json")["specs"]
    report = dict(
        device=accel,
        binaries={g: digest(bin_dir / ("simc-" + g)) for g in ("sub", "team", "extra", "core")},
        specs={},
    )
    with tempfile.TemporaryDirectory() as temp, Pool(bin_dir, 1) as pool:
        root = Path(temp)
        for i, k in enumerate(sorted(roster)):
            if subset and k not in subset:
                continue
            r = data["specs"][k][33 if i % 2 else 42]
            cfg = np.array(r["static"], np.float32)
            schema = read(panel / k / "schema.json")
            warm = roster[k]["initial"]
            choice = Task(
                group=roster[k]["group"],
                profile=pack / "train" / r["profile"],
                targets=2,
                seconds=90,
                base=30_301_111_000 + 100 * i,
                count=2 if warm else 5,
                mode="teacher",
                record="learn",
                width=len(schema["features"]),
                natural=True,
                lust=25,
                potion=False,
                lag_ms=45,
                waves=((15, 18, 2), (54, 22, 3)),
            )
            teacher = pool.call(choice)
            if warm:
                blob = (panel / k / "initial.rly").read_bytes()
            else:
                torch.manual_seed(i)
                mask = learnable(teacher.steps)
                blob, _ = foundation.bootstrap(schema, teacher.steps[mask], device, epochs=3)
            folder = root / k
            folder.mkdir()
            base = folder / "base"
            static = folder / "cfg"
            head = folder / "head"
            atomic(base, blob)
            atomic(static, cfg.tobytes())
            model = initialize({k: schema}, {k: blob}, data["width"], device, 100 + i)
            atomic(head, model[k])
            start = 22 if i % 2 else 41
            task = replace(
                choice,
                count=2,
                base=choice.base + 20,
                mode="pure",
                actor=base,
                head=head,
                static=static,
                record="dagger",
                takeover=start,
            )
            greedy = pool.call(task)
            native = pool.call(
                replace(task, mode="off", actor=None, head=None, static=None, record="summary")
            )
            ppo = pool.call(replace(task, record="learn", temperature=0.92))
            batch = [
                Episode(cfg, teacher=teacher, base=base),
                Episode(cfg, rollout=greedy),
                Episode(cfg, rollout=ppo, control=replace(greedy, steps=None), temperature=0.92),
            ]
            weights, stats = fit_specialists(model, {k: batch}, device, 101 + i, steps=2, batch_size=64)
            check(weights[k] != model[k] and stats["policy_steps"] > 0, "ineffective update")
            atomic(head, weights[k])
            trained = pool.call(replace(task, record="summary"))
            check_prefix(Scene(k, r["id"], 2, 90, takeover=start), [native, greedy, ppo, trained])
            block = stats["specs"][k]
            report["specs"][k] = dict(
                config=r["id"],
                teacher=len(teacher.steps),
                dagger=block["dagger_labels"],
                pg=block["policy_steps"],
                trace_error=block["trace_error"],
                prefix=len(trained.score),
                changed=bool(np.any(greedy.score != trained.score)),
            )
            save(out, report)
            print(k, block["dagger_labels"], block["policy_steps"], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, default=Path("out/v2/sampling/pack"))
    p.add_argument("--panel", type=Path, default=Path("out/arena/panel"))
    p.add_argument("--engines", type=Path, default=Path("build/third-bridge"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("keys", nargs="*")
    args = p.parse_args()
    verify(args.pack, args.panel, args.engines, args.out, subset=args.keys)
