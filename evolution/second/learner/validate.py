"""Tiny integration smoke with an explicitly supplied training profile; no selection."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ...arena.engine import check, digest, read, save
from ...arena.learn import setup
from ..bridge.engine import DEST, Pool, Task
from . import Episode, ablate, fit_specialists, initialize
from .batch import check_clock, extra_arrays, for_action
from .model import Residual, base_actor
from .parity import compare, compile_probe


@torch.no_grad()
def logged(raw, base, cfg, s, device):
    model = Residual.load(raw, device)
    actor, _ = base_actor(base, device)
    m = model.header[1]
    legal = torch.as_tensor(
        ((s["mask"][:, None] >> np.arange(m, dtype="u8")) & 1).astype(bool), device=device
    )
    x, z, hist, prior, target = (
        torch.as_tensor(s[k].copy(), device=device) for k in ("x", "z", "hist", "prior", "target")
    )
    prior = prior[:, :m]
    detail, slots, current = (torch.as_tensor(a.copy(), device=device) for a in extra_arrays(s, m))
    logits, values, destinations = model(
        x,
        z,
        hist,
        torch.as_tensor(cfg, device=device).expand(len(s), -1),
        prior,
        legal,
        detail,
        slots,
        current,
    )
    target_error = 0.0
    if "target_scores" in s.dtype.names:
        chosen = torch.as_tensor(s["a"].copy(), device=device).long()
        valid = (
            slots.gather(1, chosen[:, None]) & (1 << torch.arange(8, dtype=torch.uint8, device=device))
        ) != 0
        recorded = torch.as_tensor(s["target_scores"].copy(), device=device)
        predicted = for_action(destinations, chosen).masked_fill(~valid, 0)
        torch.testing.assert_close(predicted, recorded, rtol=1e-5, atol=5e-5)
        target_error = float((predicted - recorded).abs().max())
    expected = target[:, :m].masked_fill(~legal, -1e9)
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=5e-5)
    torch.testing.assert_close(
        values, torch.as_tensor(s["value"].copy(), device=device), rtol=1e-5, atol=5e-5
    )
    check(torch.equal(logits.argmax(1), expected.argmax(1)), "logged greedy mismatch")
    # Recompute the frozen prior solely from the recorded (possibly restricted) x.
    prior_py = actor(x)
    torch.testing.assert_close(prior, prior_py, rtol=1e-4, atol=0.01)
    return {
        "rows": len(s),
        "target_max_abs": target_error,
        "prior_max_abs": float((prior - prior_py).abs().max()),
        "logit_max_abs": float((expected - logits).abs().max()),
        "value_max_abs": float((values - torch.as_tensor(s["value"].copy(), device=device)).abs().max()),
    }


def validate(task, schema, config, build, device, engines):
    """A single specialist, whole combats, no auxiliary instructor models or branching."""
    setup(device)
    build.mkdir(parents=True, exist_ok=True)
    probe = compile_probe(build / "probe")
    static = build / "features.f32"
    config.tofile(static)
    key = task.profile.parent.name
    parents = initialize({key: schema}, {key: task.actor}, len(config), device, 97)
    warm = Residual.load(parents[key])
    prior, _ = base_actor(task.actor, "cpu")
    restored = (prior.inv == 0).numpy()
    check(np.all(warm.inv.numpy()[restored] > 0), "suppressed features")

    def head(raw, name):
        path = build / (name + ".bin")
        path.write_bytes(raw)
        return path

    start = replace(task, head=head(parents[key], "warm"), static=static)
    with Pool(engines, 1, workspace=build) as pool:
        ref, initial, teacher, dagger, rollout, control = pool.run(
            [
                task,
                start,
                replace(task, actor=None, mode="teacher"),
                replace(start, record="dagger"),
                replace(start, temperature=1.0),
                replace(start, record="summary"),
            ]
        )
        check(
            np.array_equal(ref.score, initial.score)
            and np.array_equal(ref.steps["a"], initial.steps["a"]),
            "warm changed behavior",
        )
        examples = [
            Episode(config, teacher=teacher, base=task.actor),
            Episode(config, dagger),
            Episode(config, rollout, control),
        ]
        heads, info = fit_specialists(parents, {key: examples}, device, 133, steps=3)
        trained = heads[key]
        variants = {
            "policy": trained,
            "no_history": ablate(trained, history=False),
            "no_config": ablate(trained, config=False),
            "no_mechanics": ablate(trained, mechanics=False),
            "no_targets": ablate(trained, targets=False),
        }
        tasks = [replace(start, head=head(blob, k)) for k, blob in variants.items()]
        traces = pool.run(
            [*tasks, replace(tasks[0], temperature=1.0), replace(tasks[0], record="summary")]
        )
        _, pg = fit_specialists(
            heads, {key: [Episode(config, traces[-2], traces[-1])]}, device, 143, steps=1
        )
    records = {
        "v1": (parents[key], ref),
        "dagger": (parents[key], dagger),
        "rollout": (parents[key], rollout),
    }
    records.update({k: (raw, r) for (k, raw), r in zip(variants.items(), traces[: len(tasks)])})
    for _, r in records.values():
        check_clock(r.steps["x"], warm.mode.numpy())
    signals = np.concatenate([teacher.steps["x"], dagger.steps["x"], rollout.steps["x"]])
    scaled = ((signals - warm.mu.numpy()) * warm.inv.numpy()).clip(-8, 8)
    recovered = restored & (np.ptp(scaled, axis=0) > 0)
    changed = (Residual.load(trained).obs.weight - warm.obs.weight).detach().abs().amax(0).numpy() > 1e-5
    projectiles = np.concatenate([r.steps["z"][:, 67:192:4] for _, r in records.values()])
    check(
        np.all(projectiles >= 0) and np.all(projectiles == np.floor(projectiles)),
        "projectile count is not discrete",
    )
    return {
        "spec": key,
        "profile_sha256": digest(task.profile),
        "static_sha256": digest(static),
        "static_width": len(config),
        "base_sha256": digest(task.actor),
        "engine_sha256": digest(engines / ("simc-" + task.group)),
        "warm_identical": True,
        "causal_clock": True,
        "dagger_queries": int(dagger.metrics["queries"].sum()),
        "repaired_scales": int(restored.sum()),
        "repaired_varying": int(np.sum(restored & (np.ptp(signals, axis=0) > 0))),
        "repaired_after_scaling": int(recovered.sum()),
        "repaired_updated_columns": int(np.sum(changed & recovered)),
        "repaired_names": np.asarray(schema["features"])[recovered].tolist(),
        "projectile_max": int(projectiles.max()),
        "projectile_nonzero": int(np.count_nonzero(projectiles)),
        "projectile_scale": float(1.0 / warm.z_inv[67]),
        "projectile_clipped": int(np.sum(projectiles > 12)),
        "fit": info,
        "ppo_after_fit": pg,
        "seed": task.base,
        "n": task.count,
        "logged": {
            k: logged(raw, task.actor, config, r.steps, device) for k, (raw, r) in records.items()
        },
        "cpp": compare(probe, trained, config, traces[0].steps, device),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", type=Path)
    p.add_argument("--group", default="core")
    p.add_argument("--targets", default=5, type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--build", type=Path, default=Path("out/v3/learner"))
    p.add_argument("--out", type=Path, default=Path("out/v3/learner/bridge.json"))
    p.add_argument("--engines", type=Path, default=DEST)
    p.add_argument("--static", type=Path)
    p.add_argument("--baseline", type=Path, help="training directory containing schema and initial.rly")
    args = p.parse_args()
    cfg = (
        np.fromfile(args.static, "<f4")
        if args.static
        else np.random.default_rng(62).uniform(size=450).astype("<f4")
    )
    legacy = args.baseline or args.profile.parent
    meta = read(legacy / "schema.json")
    task = Task(
        args.group,
        args.profile,
        args.targets,
        90,
        30_200_001_000,
        2,
        legacy / ("initial.rly" if (legacy / "initial.rly").is_file() else "v1.rly"),
        "learn",
        width=len(meta["features"]),
    )
    report = validate(task, meta, cfg, args.build, args.device, args.engines)
    report["profile"] = args.profile.name
    report["synthetic_config"] = args.static is None
    save(args.out, report)
