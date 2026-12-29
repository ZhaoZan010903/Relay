"""Small synthetic training and parity test, independent of any encounter corpus."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ...arena.engine import check
from ...arena.learn import Actor, setup
from ..bridge.engine import Result, dtype
from . import (
    Episode,
    ablate,
    cross,
    fit_specialists,
    initialize,
    mutate,
)
from .batch import prepare
from .model import LEGACY_MAGIC, TARGETS, Residual
from .parity import compare, compile_probe


@torch.no_grad()
def sample(schema, base, config, rng):
    n, m = len(schema["features"]), len(schema["actions"])
    s = np.zeros(48, dtype=dtype(n))
    s["id"] = np.repeat([1, 2], 24)
    s["x"] = rng.normal(size=(len(s), n))
    s["z"] = rng.uniform(0, 2, size=(len(s), 256))
    s["x"][:, 0] = s["z"][:, 0] = np.tile(np.arange(24) * 2.125, 2)
    s["x"][:, 1] = 150
    s["x"][:, 2:4] = 0
    s["x"][:, 4] = np.arange(len(s)) % 2
    s["x"][:, 5] = 100 * s["x"][:, 4]
    s["a"] = rng.integers(m, size=len(s))
    s["b"] = (s["a"] + 1) % m
    s["label"] = np.where(np.arange(len(s)) % 5 == 0, s["b"], -1)
    s["mask"] = (np.uint64(1) << s["a"].astype("u8")) | (np.uint64(1) << s["b"].astype("u8"))
    s["cast"] = s["label_cast"] = s["current"] = -1
    s["entity"] = -1
    s["m"] = rng.random((len(s), 128))
    s["m"][:, :80:10] = 0
    expert_target = np.full(len(s), -1, dtype="i4")
    for j, row in enumerate(s):
        if j % 24:
            row["hist"][0] = [s[j - 1]["a"], 2.125, *s[j - 1]["z"][1:6], 1]
        choices = (0, 2, 7) if j % 2 else (1, 4, 5)
        row["entity"][list(choices)] = [10, 11, 12]
        primary = choices[j % 3]
        row["current"] = primary
        row["m"][10 * primary] = 1
        for a in (row["a"], row["b"]):
            if a:
                options = 1 << choices[0] if a == m - 1 else sum(1 << k for k in choices)
                row["target_mask"][a] = options
                if a == row["a"]:
                    row["cast"] = choices[0] if a == m - 1 else primary
                else:
                    expert_target[j] = choices[0] if a == m - 1 else choices[(j + 1) % 3]
            if row["label"] == a:
                row["label_cast"] = expert_target[j]
    base_logits = Actor.load(base, schema, "cpu")(torch.tensor(s["x"].copy()))
    s["prior"][:, :m] = s["target"][:, :m] = base_logits.numpy()
    s["lp"] = (
        base_logits[np.arange(len(s)), s["a"].copy()]
        - torch.logsumexp(base_logits[np.arange(len(s))[:, None], np.stack([s["a"], s["b"]], 1)], 1)
    ).numpy()
    c = s[::4].copy()
    c["q"] = rng.uniform(98, 102, size=len(c))
    teacher = s.copy()
    teacher["prior"] = 0
    teacher["a"] = teacher["label"] = s["b"]
    teacher["cast"] = teacher["label_cast"] = expert_target
    return Episode(
        config,
        Result(np.array([99, 101]), 0, 0, s),
        Result(np.array([100, 100]), 0, 0, c),
        Result(np.array([100, 100]), 0, 0, teacher),
        base=base,
    )


def legacy_head(model):
    import struct
    import zlib

    header = struct.pack("<6I", *model.header)
    body = header + b"".join(
        p.detach().cpu().numpy().astype("<f4").tobytes() for p in model.layout(legacy=True)
    )
    return LEGACY_MAGIC + body + struct.pack("<I", zlib.crc32(body))


def exercise(probe, device):
    setup(device)
    torch.manual_seed(31)
    rng = np.random.default_rng(77)
    schemas = {}
    bases = {}
    examples = {}
    for n, m in ((465, 23), (512, 64)):
        k = str(m)
        names = [
            "elapsed",
            "fight_remains",
            "fixed_duration",
            "legal_skill",
            "target_1_health_known",
            "target_1_health_pct",
            "buff_special_up",
            "trait_1_rank",
            "cd_special_remains",
        ]
        schemas[k] = {
            "schema_id": m,
            "features": names + [str(i) for i in range(n - len(names))],
            "actions": range(m),
        }
        actor = Actor(schemas[k], "cpu", (32, 16))
        actor.inv[6:9] = 0
        bases[k] = actor.dump()
        ep = sample(schemas[k], bases[k], rng.uniform(size=656), rng)
        examples[k] = [replace(ep, control=replace(ep.control, steps=None))]
    parents = initialize(schemas, bases, 656, device, 42)
    trained, info = fit_specialists(parents, examples, device, 44, steps=3)
    check(
        info["policy_steps"] == 96
        and info["dagger_labels"] == 20
        and info["teacher_steps"] == 96
        and info["teacher_target_steps"] > 0
        and info["dagger_target_steps"] > 0
        and info["active_target_skills"] > 0
        and not info["distill_steps"]
        and not info["counterfactuals"],
        "specialist training mix",
    )
    parity = []
    for key, [episode] in examples.items():
        start = initialize({key: schemas[key]}, bases, 656, device, 42)[key]
        branch, _ = fit_specialists({key: start}, {key: [episode]}, device, 44, steps=3)
        check(
            start == parents[key] and branch[key] == trained[key], "cohort changed independent training"
        )
        raw = trained[key]
        model = Residual.load(raw)
        check(model.dump() == raw and (model.inv[6:9] > 0).all(), "dead residual inputs")
        check(
            (Actor.load(bases[key], schemas[key], "cpu").inv[6:9] == 0).all(),
            "base normalization changed",
        )
        check(model.flags & TARGETS and model.detail.weight.any(), "disabled conditional learning")
        check(model.target_skill.any() and model.target_seen.any(), "no target gradients")
        check(ablate(raw, targets=False) != raw, "target ablation")
        legacy = legacy_head(Residual.load(start))
        check(Residual.load(legacy).dump() == start, "nonidentity migration")
        check(ablate(legacy, targets=False) == legacy, "legacy target ablation changed bytes")
        mutated = mutate(raw, 121, rate=1.0)
        check(mutated == mutate(raw, 121, rate=1.0) and mutated != raw, "seeded mutation")
        check(not torch.equal(Residual.load(mutated).target_skill, model.target_skill), "target mutation")
        for head in (
            legacy,
            cross(legacy, raw, 0.4),
            mutated,
            ablate(raw, targets=False),
            start,
            raw,
            ablate(raw, history=False),
            ablate(raw, mechanics=False),
            ablate(raw, config=False),
        ):
            parity.append(compare(probe, head, episode.config, episode.rollout.steps, device))

        def rejected(entry, key=key, **kwargs):
            try:
                fit_specialists(parents, {key: [entry]}, device, 44, steps=1, **kwargs)
            except (TypeError, ValueError):
                return
            raise AssertionError("accepted disallowed training data or optimizer settings")

        # Altering logged outputs and audit-only entity IDs cannot bias fitting.
        changed = episode.teacher.steps.copy()
        for col in ("target", "target_scores", "prior", "value", "entity"):
            changed[col] = 17
        teacher_only = replace(episode, rollout=None, control=None)
        perturbed = replace(teacher_only, teacher=replace(episode.teacher, steps=changed))

        def fit_one(item, key=key):
            return fit_specialists(parents, {key: [item]}, device, 44, steps=2)[0][key]

        check(fit_one(teacher_only) == fit_one(perturbed), "post-decision leakage")
        # DAgger supervision belongs to the queried expert's skill, not the rollout's skill.
        batch, _ = prepare(model, [replace(episode, control=None)])
        shown = episode.rollout.steps
        np.testing.assert_array_equal(
            batch["dagger"]["cast"].cpu().numpy(), shown["label_cast"][shown["label"] >= 0]
        )
        old = episode.teacher.steps.copy()
        old["cast"][0] = 8
        rejected(replace(episode, teacher=replace(episode.teacher, steps=old)))
        rejected(episode, student=True)
        rejected(episode, shared=True)
        rejected(replace(episode, control=episode.rollout))
        old = episode.rollout.steps.copy()
        old["x"][:, 2] = 1
        rejected(replace(episode, rollout=replace(episode.rollout, steps=old)))
        old["x"][:, 2] = 0
        old["lp"] += 1
        rejected(replace(episode, rollout=replace(episode.rollout, steps=old)))
    return {"training": info, "parity": parity, "cohort_byte_identical": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--build", type=Path, default=Path("out/v3/learner"))
    args = p.parse_args()
    print(json.dumps(exercise(compile_probe(args.build / "probe"), args.device), allow_nan=False))
