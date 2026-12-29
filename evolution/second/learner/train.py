"""Independent specialization updates with BC, visited-state correction and paired PPO."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ...arena.engine import check
from .batch import check_clock, for_action, joint_logp, log_probs, observations, prepare
from .model import FULL, TARGETS, Residual, spec_seed

CONFIG_DROPOUT = 0.20


def losses(model, batches, size, generator, pending):
    metrics = {}
    total = 0.0
    # Fuse all observations into one pass. Current-policy PPO keeps its
    # precise condition vector, independent of the demonstration dropout.
    sampled, inputs = [], []
    for kind, data in batches.items():
        a = data["a"]
        idx = torch.randint(len(a), (min(size, len(a)),), device=a.device, generator=generator)
        sampled.append((kind, data, idx))
        fields = list(observations(data, idx))
        if kind != "pg":
            keep = torch.rand(len(idx), 1, device=a.device, generator=generator) >= CONFIG_DROPOUT
            fields[3] = fields[3] * keep
        inputs.append(fields)
    features = inputs[0] if len(inputs) == 1 else tuple(torch.cat(cols) for cols in zip(*inputs))
    scores, values, targets = model(*features, supervise=True)
    start = 0
    for kind, data, idx in sampled:
        end = start + len(idx)
        score, value, target = scores[start:end], values[start:end], targets[start:end]
        start = end
        action, cast = data["a"][idx], data["cast"][idx]
        if kind == "pg":
            # PPO retains the parent's reachable support throughout this
            # update. Training newly labelled skills cannot retroactively
            # change the probability of an already collected trajectory.
            slots = data["target_mask"][idx]
            policy = model.policy_targets(target, slots, data["current"][idx])
            logs = log_probs(score, policy, data["legal"][idx], slots, data["temp"][idx])
            ratio = (joint_logp(logs, action, cast) - data["lp"][idx]).clamp(-7, 7).exp()
            adv = data["adv"][idx]
            w = data["weight"][idx]
            pg = -(w * torch.minimum(ratio * adv, ratio.clamp(0.86, 1.14) * adv)).mean()
            old, old_t = data["old"][idx], data["old_targets"][idx]
            # Chain rule for the full joint KL, over all legal skills.
            kl_target = (old_t.exp() * (old_t - logs[1])).sum(2)
            kl = (w * (old.exp() * (old - logs[0] + kl_target)).sum(1)).mean()
            critic = (w * F.smooth_l1_loss(value, data["returns"][idx], reduction="none")).mean()
            metrics.update(ppo_loss=pg, kl=kl, value_loss=critic)
            total = total + pg + 1.1 * kl + 0.18 * critic
        else:
            multi = data["multi"][idx]
            pending |= (
                multi[:, None] & (action[:, None] == torch.arange(score.shape[1], device=score.device))
            ).any(0)
            bc = F.cross_entropy(score, action)
            # Missing and forced targets have no target loss. In particular
            # a missing target is never converted into a slot-zero example.
            tc = F.cross_entropy(
                for_action(target, action),
                cast.masked_fill(~multi, -1),
                ignore_index=-1,
                reduction="sum",
            ) / multi.sum().clamp_min(1)
            metrics[kind + "_loss"] = bc
            metrics[kind + "_target_loss"] = tc
            total = total + (bc + tc) * (0.18 if "pg" in batches else 1.0) * (
                1.5 if kind == "dagger" else 1.0
            )
    return total, metrics


def fit_specialists(parents, episodes, device, seed, *, steps=24, lr=0.002, batch_size=512):
    """A single independently trained actor/critic per specialization."""
    check(episodes and steps > 0 and batch_size > 0 and 0 < lr < 1, "invalid optimizer configuration")
    torch.manual_seed(seed)
    models, specs, batches = {}, {}, {}
    for key, cohort in sorted(episodes.items()):
        model = Residual.load(parents[key], device)
        check(model.flags in (FULL, FULL | TARGETS), "expected complete specialist policy")
        mode = model.mode.cpu().numpy()
        for episode in cohort:
            if episode.control is not None:
                check(
                    episode.rollout is not None
                    and episode.control.steps is None
                    and not getattr(episode.control, "controls", 0),
                    "PPO requires a greedy whole-combat summary",
                )
            for result in (episode.rollout, episode.teacher):
                if result is None:
                    continue
                rows = result.steps
                check(
                    rows is not None and np.all(rows["x"][:, 2] == 0),
                    "trace predates causal observations",
                )
                check_clock(rows["x"], mode)
                check(
                    not np.any(rows["q"]) and not getattr(result, "controls", 0), "branch data forbidden"
                )
        models[key] = model
        batches[key], specs[key] = prepare(model, cohort)
    active = [k for k, v in batches.items() if v]
    check(active, "no eligible fitting records")
    params = [p for k in active for p in models[k].parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    generators = {k: torch.Generator(device=device).manual_seed(spec_seed(k, seed)) for k in active}
    sums = {k: {} for k in active}
    pending = {k: models[k].target_seen.bool().clone() for k in active}
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for k in active:
                loss, parts = losses(models[k], batches[k], batch_size, generators[k], pending[k])
                loss.backward()
                for name, value in parts.items():
                    sums[k][name] = sums[k].get(name, 0.0) + value.detach()
            for k in active:
                module = models[k]
                torch.nn.utils.clip_grad_norm_(
                    [p for name, p in module.named_parameters() if not name.startswith("shared.")], 1.0
                )
                torch.nn.utils.clip_grad_norm_(module.shared.parameters(), 1.0)
            opt.step()
    for k, item in sums.items():
        values = torch.stack(list(item.values())).cpu().numpy() / steps
        check(np.isfinite(values).all(), "nonfinite fit diagnostics")
        models[k].set_target_gate(pending[k])
        specs[k].update(zip(item, values.tolist()))
    for k, model in models.items():
        specs[k]["active_target_skills"] = int(model.target_seen.sum())
    metrics = {
        "specs": specs,
        "protocol": "specialist_bc_dagger_paired_ppo",
        "joint_targets": True,
        "supervised_config_dropout": CONFIG_DROPOUT,
        "shared": False,
        "student": False,
        "device": str(device),
        "updates": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": int(seed),
        "active_specs": len(active),
    }
    for name in (
        "episodes",
        "policy_steps",
        "counterfactuals",
        "teacher_steps",
        "dagger_labels",
        "distill_steps",
        "teacher_target_steps",
        "dagger_target_steps",
        "pg_target_steps",
        "teacher_secondary",
        "dagger_secondary",
        "pg_secondary",
        "active_target_skills",
    ):
        metrics[name] = sum(s[name] for s in specs.values())
    return {k: m.dump() for k, m in models.items()}, metrics


# Retain the historical import, with exactly the same restricted training API.
fit = fit_specialists
