"""Convert bridge traces into masked, strictly pre-decision observations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ...arena.engine import check
from .model import base_actor


@dataclass
class Episode:
    config: object
    rollout: object = None
    control: object = None
    teacher: object = None
    temperature: float = 1.0
    base: bytes | Path | None = None


def check_clock(x, mode):
    """Verify bridge estimates independently. Subtlety has no target HP columns."""
    t, left, fixed = x[:, :3].T
    check(
        np.all(fixed == 0) and np.all((left >= 5) & (left <= 360) & (left % 5 == 0)),
        "noncausal fight clock",
    )
    check(np.all(left[t < 10] == 150), "exact opening horizon")
    for i in np.flatnonzero(mode > 0):
        check(np.array_equal(x[:, i], left <= mode[i]), "hidden exact time threshold")
    slots = np.flatnonzero(mode == -2)
    if not len(slots):
        return
    hp = np.full(len(x), -1.0, dtype="f4")
    for i in slots:
        seen = x[:, i - 1] > 0
        h = x[:, i]
        check(np.all((h >= 0) & (h <= 100) & (h % 10 == 0)) and not h[~seen].any(), "exact target health")
        hp = np.where(seen & (hp < 0), h, hp)
    valid = (t >= 10) & (hp >= 0) & (hp < 100)
    expected = np.full_like(t, 150)
    h = hp[valid]
    expected[valid] = (5 * np.floor(np.floor(t[valid] / 5) * h / (100 - h) + 0.5)).clip(5, 360)
    check(np.array_equal(left, expected), "remaining time was not estimated from current health")


def extra_arrays(s, actions):
    """Read observation-only target inputs, preserving unknowns on old trajectories."""
    from ..bridge.engine import dtype, legacy_dtype

    n = s["x"].shape[1]
    if s.dtype == legacy_dtype(n):
        return (
            np.zeros((len(s), 128), "f4"),
            np.zeros((len(s), actions), "u1"),
            np.full(len(s), -1, "i8"),
        )
    check(s.dtype == dtype(n), "unknown trajectory layout")
    detail, slots, current = s["m"], s["target_mask"], s["current"]
    check(
        np.all((detail >= 0) & (detail <= 1))
        and np.all((current >= -1) & (current < 8))
        and not slots[:, 0].any()
        and not slots[:, actions:].any(),
        "invalid target observation",
    )
    return detail, slots[:, :actions], current.astype("i8")


def pick(z, a):
    return z.gather(1, a[:, None]).squeeze(1)


def for_action(z, a):
    """Select one conditional target row per training example."""
    return z.gather(1, a[:, None, None].expand(-1, 1, 8)).squeeze(1)


def log_probs(logits, targets, legal, target_mask, temperature):
    """P(a,t|s) = P(a|s) P(t|a,s), with unit conditional mass for no destination."""

    def normalized(values, allowed, scale):
        masked = values.masked_fill(~allowed, -torch.inf)
        gap = masked - masked.amax(-1, keepdim=True)
        # Invalid outcomes have zero probability even at high temperature.
        # Store a finite sentinel so the KL includes no 0 * inf products.
        return (gap / scale).log_softmax(-1).masked_fill(~allowed, -1e9)

    action = normalized(logits, legal, temperature[:, None])
    # A no-destination row has a single dummy outcome in the probability
    # calculation only. It cannot become a cast label or affect inference.
    bits = 1 << torch.arange(8, device=logits.device, dtype=torch.uint8)
    allowed = ((target_mask[:, :, None] & bits) != 0) & (targets != -1e9)
    fallback = (target_mask == 0)[:, :, None] & (bits == 1)
    conditional = normalized(
        targets.masked_fill(fallback, 0), allowed | fallback, temperature[:, None, None]
    )
    return action, conditional


def joint_logp(logs, action, cast):
    a, t = logs
    dest = pick(for_action(t, action), cast.clamp_min(0))
    return pick(a, action) + dest.masked_fill(cast < 0, 0)


def observations(data, idx):
    return tuple(data[k][idx] for k in ("x", "z", "hist")) + (
        data["configs"][data["cfg"][idx]],
        data["prior"][idx],
        data["legal"][idx],
        data["m"][idx],
        data["target_mask"][idx],
        data["current"][idx],
    )


@torch.no_grad()
def prepare(model, episodes):
    n, actions, d, _, _, crc = model.header
    dev = model.mu.device
    actor = None
    configs, chunks, gains = [], {}, []
    previous = None
    stats = {
        kind + suffix: 0
        for kind in ("teacher", "dagger", "pg")
        for suffix in ("_target_steps", "_secondary")
    }

    def add(kind, s, **labels):
        if not len(s):
            return
        check(
            s["x"].shape[1] == n
            and (s["mask"] != 0).all()
            and (actions == 64 or not np.any(s["mask"] >> np.uint64(actions))),
            "invalid trace dimensions or mask",
        )
        rows = np.arange(len(s))
        legal = ((s["mask"][:, None] >> np.arange(actions, dtype="u8")) & 1).astype(bool)
        act = s["label" if kind == "dagger" else "a"].astype("i8")
        check(
            np.all((act >= 0) & (act < actions)) and legal[rows, act].all(),
            "illegal training label",
        )
        detail, slots, current = extra_arrays(s, actions)
        cast = (
            s["label_cast" if kind == "dagger" else "cast"].astype("i8")
            if "cast" in s.dtype.names
            else np.full(len(s), -1, dtype="i8")
        )
        options = slots[rows, act]
        check(
            not slots[~legal].any()
            and np.all((cast >= -1) & (cast < 8))
            and np.all((cast == -1) | (((options >> cast.clip(min=0)) & 1) != 0))
            and (kind != "pg" or np.all((cast == -1) == (options == 0))),
            "illegal or missing cast target",
        )
        # Singletons (including explicit retarget operations) contribute
        # exactly zero conditional loss and never unlock a new skill.
        multi = (cast >= 0) & ((options & (options - 1)) != 0)
        stats[kind + "_target_steps"] += int(multi.sum())
        stats[kind + "_secondary"] += int((multi & (current >= 0) & (cast != current)).sum())
        hist = s["hist"]
        check(
            np.all((hist[:, :, 0] >= 0) & (hist[:, :, 0] < actions))
            and np.all(hist[:, :, 0] == np.floor(hist[:, :, 0]))
            and np.all((hist[:, :, 7] == 0) | (hist[:, :, 7] == 1)),
            "invalid history",
        )
        entry = dict(
            x=s["x"],
            z=s["z"],
            hist=hist,
            legal=legal,
            m=detail,
            target_mask=slots,
            current=current,
            a=act,
            cast=cast,
            multi=multi,
            cfg=np.full(len(s), len(configs) - 1, dtype="i8"),
            **labels,
        )
        if kind != "teacher":
            entry["prior"] = s["prior"][:, :actions]
        chunks.setdefault(kind, []).append(entry)

    for e in episodes:
        cfg = np.asarray(e.config, dtype="f4")
        check(cfg.shape == (d,) and np.isfinite(cfg).all(), "static configuration")
        configs.append(cfg)
        if e.teacher is not None:
            check(e.base is not None, "teacher training requires Episode.base")
            if e.base != previous:
                actor, base_crc = base_actor(e.base, dev)
                check(base_crc == crc, "mismatched base actor")
                previous = e.base
            add("teacher", e.teacher.steps)
        if e.rollout is not None:
            s = e.rollout.steps
            add("dagger", s[s["label"] >= 0])
        if e.control is not None:
            c = e.control
            s = e.rollout.steps
            check(
                np.isfinite(e.temperature)
                and e.temperature > 0
                and e.rollout.score.shape == c.score.shape,
                "unpaired PPO",
            )
            delta = (e.rollout.score - c.score) / np.maximum(c.score, 1.0)
            ids = s["id"] - 1
            check(
                np.isfinite(delta).all() and np.all((ids >= 0) & (ids < len(delta))),
                "invalid PPO returns",
            )
            weight = 1.0 / np.bincount(ids, minlength=len(delta))[ids]
            gains.extend(delta.tolist())
            add(
                "pg",
                s,
                lp=s["lp"],
                temp=np.full(len(s), e.temperature),
                weight=weight,
                returns=delta[ids],
            )

    batches, counts = {}, {}
    trace_error = 0.0
    cfg_tensor = torch.as_tensor(np.stack(configs), device=dev)
    for kind, items in chunks.items():
        data = {}
        for k in items[0]:
            a = np.concatenate([row[k] for row in items])
            if a.dtype.kind == "f":
                a = a.astype("f4", copy=False)
                check(np.isfinite(a).all(), "nonfinite training observation")
            data[k] = torch.as_tensor(a, device=dev)
        data["configs"] = cfg_tensor
        if kind == "teacher":
            # The original actor sees only recorded x. Never read the
            # demonstration's policy logits, target logits or critic.
            data["prior"] = torch.cat([actor(x) for x in data["x"].split(4096)])
        if kind == "pg":
            scores, values, targets = zip(
                *(
                    model(*observations(data, j))
                    for j in torch.arange(len(data["a"]), device=dev).split(2048)
                )
            )
            logs = log_probs(
                torch.cat(scores), torch.cat(targets), data["legal"], data["target_mask"], data["temp"]
            )
            trace_error = float((joint_logp(logs, data["a"], data["cast"]) - data["lp"]).abs().max())
            check(trace_error < 0.05, ("off-policy rollout log probability", trace_error))
            data["old"], data["old_targets"] = logs
            data["weight"] /= data["weight"].mean()
            data["returns"] = (data["returns"] / 0.05).clamp(-5, 5)
            adv = data["returns"] - torch.cat(values)
            w = data["weight"]
            center = adv - (adv * w).mean()
            data["adv"] = (center / (center.square() * w).mean().sqrt().clamp_min(0.14)).clamp(-3, 3)
        batches[kind] = data
        counts[kind] = len(data["a"])
    stats.update(
        episodes=len(gains),
        policy_steps=counts.get("pg", 0),
        counterfactuals=0,
        dagger_labels=counts.get("dagger", 0),
        teacher_steps=counts.get("teacher", 0),
        distill_steps=0,
        trace_error=trace_error,
        exploration_mean=float(np.mean(gains)) if gains else None,
    )
    return batches, stats
