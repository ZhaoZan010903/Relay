"""Conditional actor and critic. Frozen heads are paired with their original RLYACT01."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...arena.engine import check
from ...arena.learn import Actor

LEGACY_MAGIC, MAGIC = b"RLYV2R02", b"RLYV3R01"
HEADER = struct.Struct("<6I")
HISTORY, MECHANICS, CONFIG, STUDENT, TARGETS = 1, 2, 4, 8, 16
FULL = HISTORY | MECHANICS | CONFIG
# These units correspond to the flattened gen2 bridge observations.
Z_SCALE = (
    [
        300,
        1,
        1,
        40,
        1.5,
        8,
        5,
        5,
        3,
        3,
        6,
        1,
        5,
        5,
        5,
        4,
    ]
    + [1, 1, 1, 1, 12, 1] * 3
    + [1] * 9
    + [20]
    + [1] * 20
    + [3, 1.5, 30, 3] * 32  # cast, GCD, recharge (seconds), already launched projectiles (count)
    + [3] * 64
)
H_SCALE = [1.5, 1, 1, 40, 1.5, 8, 1]


def observation_mode(name):
    """Mark health and time columns for causal trace checks and legacy readers."""
    if name.startswith("fight_le_"):
        return float(name.removeprefix("fight_le_"))
    if name.startswith("target_") and name.endswith("_health_pct"):
        return -2.0
    if (
        name in {"fixed_duration", "shadow_techniques_ge_5", "priority_rotation"}
        or name.startswith(("in_flight_", "swing_"))
        or name.endswith(("_react", "_incoming"))
    ):
        return -1.0
    return 0.0


def feature_unit(name):
    """Reference units for fields constant under a first-generation training set."""
    if name in ("elapsed", "fight_remains"):
        return 120.0
    if name in ("agility", "intellect", "strength", "attack_power", "spell_power"):
        return 2000.0
    if name.endswith("_pct"):
        return 100.0
    if name.startswith("mana_"):
        return 10000.0
    if name.startswith("cd_") and name.endswith(("_recharge", "_remains", "_effective_duration")):
        return 30.0
    if name in ("cast_remains", "channel_remains", "gcd_remains") or name.startswith(
        ("trigger_gcd_", "base_cast_")
    ):
        return 2.0
    if name.endswith("_remains"):
        return 10.0
    if name.endswith(("_action", "_target_slot")) or name in (
        "previous_gcd",
        "previous_off_gcd",
        "targets",
    ):
        return 8.0
    if name.startswith(("resource_", "type_")):
        return 5.0
    if name.startswith(("cost_", "energy_cost_")):
        return 20.0
    if name.endswith(("_current", "_deficit", "_max", "_regen")):
        return 4.0 if name.startswith(("combo_", "rune_", "chi_", "soul_shard", "holy_power")) else 50.0
    return 1.0


def residual_scale(schema, mu, inv):
    """Keep measured nonzero inverse scales. Repair only the new residual's dead inputs."""
    mu = np.asarray(mu, dtype="f4")
    inv = np.asarray(inv, dtype="f4")
    units = np.array([feature_unit(str(name)) for name in schema["features"]], dtype="f4")
    check(mu.shape == inv.shape == units.shape, "feature scale dimensions")
    return np.where(inv == 0, 1.0 / np.maximum(units, np.abs(mu)), inv).astype("f4")


def spec_seed(key, seed):
    return (int(seed) ^ (zlib.crc32(key.encode()) << 30)) & ((1 << 63) - 1)


def base_actor(base, device, schema=None):
    blob = Path(base).read_bytes() if isinstance(base, (str, Path)) else base
    n, _, _, m, tag, _ = HEADER.unpack_from(blob, 8)
    check(0 < n <= 512 and 0 < m <= 64, "base dimensions")
    if schema is None:
        schema = {"features": range(n), "actions": range(m), "schema_id": tag}
    return Actor.load(blob, schema, device).requires_grad_(False), int.from_bytes(blob[-4:], "little")


class Shared(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.config = nn.Linear(width, 24)
        self.mechanics = nn.Linear(256, 24)
        self.memory = nn.Linear(12 * 11, 16)
        self.context = nn.Linear(112, 64)
        self.state = nn.Linear(64, 48)
        self.query = nn.Linear(48, 4)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)


class Residual(nn.Module):
    def __init__(self, n, m, width, schema_id, flags, crc):
        super().__init__()
        check(
            0 < n <= 512 and 0 < m <= 64 and 0 < width <= 2048 and 0 <= flags < 32, "residual dimensions"
        )
        self.header = (n, m, width, schema_id, flags, crc)
        self.register_buffer("mode", torch.zeros(n))
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("inv", torch.ones(n))
        self.register_buffer("z_inv", torch.tensor(Z_SCALE, dtype=torch.float32).reciprocal())
        self.register_buffer("h_inv", torch.tensor(H_SCALE, dtype=torch.float32).reciprocal())
        self.shared = Shared(width)
        self.obs = nn.Linear(n, 32)
        self.choices = nn.Linear(2 * m, 16)
        self.tokens = nn.Parameter(torch.empty(m, 4).uniform_(-0.5, 0.5))
        self.output = nn.Linear(48, m + 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        # Append all new weights after the old binary payload. A zero linear
        # projection can learn immediately through the existing active ReLUs.
        self.detail = nn.Linear(128, 48)
        self.target_context = nn.Linear(48, 24)
        self.target_skill = nn.Parameter(torch.zeros(m, 24))
        self.register_buffer("target_seen", torch.zeros(m))
        for layer in (self.detail, self.target_context):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @property
    def flags(self):
        return self.header[4]

    def layout(self, *, legacy=False):
        yield from (self.mu, self.inv, self.mode, self.z_inv, self.h_inv, self.tokens)
        for layer in (self.obs, self.choices, *self.shared.children(), self.output):
            yield layer.bias
            yield layer.weight.T
        if not legacy:
            for layer in (self.detail, self.target_context):
                yield layer.bias
                yield layer.weight.T
            yield self.target_skill
            yield self.target_seen

    @torch.no_grad()
    def dump(self):
        arrays = [p.detach().contiguous().cpu().numpy().astype("<f4", copy=False) for p in self.layout()]
        check(all(np.isfinite(a).all() for a in arrays), "nonfinite residual")
        body = HEADER.pack(*self.header) + b"".join(a.tobytes() for a in arrays)
        return MAGIC + body + struct.pack("<I", zlib.crc32(body))

    @classmethod
    @torch.no_grad()
    def load(cls, raw, device="cpu"):
        check(
            raw[:8] in (MAGIC, LEGACY_MAGIC)
            and len(raw) > 36
            and zlib.crc32(raw[8:-4]) == int.from_bytes(raw[-4:], "little"),
            "residual CRC",
        )
        model = cls(*HEADER.unpack_from(raw, 8))
        legacy = raw[:8] == LEGACY_MAGIC
        check(not legacy or not model.flags & TARGETS, "legacy target flag")
        fields = list(model.layout(legacy=legacy))
        flat = np.frombuffer(raw[32:-4], "<f4").copy()
        check(
            np.isfinite(flat).all() and flat.size == sum(p.numel() for p in fields),
            "residual payload",
        )
        src = torch.from_numpy(flat)
        pos = 0
        for p in fields:
            p.copy_(src[pos : pos + p.numel()].view(p.shape))
            pos += p.numel()
        check(torch.all((model.target_seen == 0) | (model.target_seen == 1)), "invalid target gate")
        return model.to(device)

    def set_target_gate(self, seen):
        self.target_seen.copy_(seen)
        n, m, d, tag, flags, crc = self.header
        self.header = (n, m, d, tag, (flags & ~TARGETS) | TARGETS * int(bool(seen.any())), crc)

    def policy_targets(self, logits, target_mask, current):
        """Leave untrained skills fully deterministic, including at positive temperature."""
        multiple = (target_mask & (target_mask - 1)) != 0
        active = multiple & self.target_seen.bool()[None] & bool(self.flags & TARGETS)
        bits = 1 << torch.arange(8, device=current.device, dtype=torch.uint8)
        preferred = (1 << current.clamp_min(0)).to(torch.uint8)[:, None] & target_mask
        preferred = torch.where(
            (current[:, None] >= 0) & (preferred > 0), preferred, target_mask & -target_mask
        )
        fallback = torch.where(preferred[:, :, None] == bits, 0.0, -1e9)
        return torch.where(active[:, :, None], logits, fallback)

    def forward(
        self,
        x,
        z,
        hist,
        config,
        prior,
        legal,
        m=None,
        target_mask=None,
        current=None,
        *,
        supervise=False,
        ordered=False,
    ):
        common = self.shared
        actions = prior.shape[1]
        scaled = ((x - self.mu) * self.inv).clamp(-8, 8)
        gap = (prior - prior.masked_fill(~legal, -torch.inf).amax(1, keepdim=True)).clamp(-16, 0) / 8
        choices = torch.cat((legal.float(), gap.masked_fill(~legal, 0)), dim=1)
        z = (z * self.z_inv).clamp(-4, 4) if self.flags & MECHANICS else torch.zeros_like(z)
        ids = hist[:, :, 0].long()
        tokens = self.tokens[ids] * hist[:, :, 7:]
        memory = torch.cat((tokens, (hist[:, :, 1:] * self.h_inv).clamp(-4, 4)), dim=2).flatten(1)
        if not self.flags & HISTORY:
            memory = torch.zeros_like(memory)
        if not self.flags & CONFIG:
            config = torch.zeros_like(config)
        parts = [
            self.obs(scaled),
            self.choices(choices),
            common.config(config),
            common.mechanics(z),
            common.memory(memory),
        ]
        hidden = F.relu(common.context(F.relu(torch.cat(parts, dim=1))))
        state = common.state(hidden)
        if m is not None and self.flags & MECHANICS:
            state = state + self.detail(m)
        state = F.relu(state)
        out = self.output(state)
        # Skill-local scoring for bridge slots 0..31, in addition to full state fusion.
        skills = z[:, 64:192].reshape(-1, 32, 4)
        specific = (skills * common.query(state)[:, None, :]).sum(-1)
        score = prior + 4 * (out[:, :actions] + F.pad(specific, (0, actions - 32)))
        result = score.masked_fill(~legal, -1e9), out[:, actions]
        if target_mask is None:
            return result
        # The current slot comes from the pre-decision frame, never a label.
        target_mask = target_mask[:, :actions]
        slots = torch.arange(8, device=x.device, dtype=torch.uint8)
        valid = (target_mask[:, :, None] & (1 << slots)) != 0
        primary = (current[:, None] == slots).float()
        rows = m[:, :80].reshape(-1, 8, 10) if self.flags & MECHANICS else x.new_zeros(len(x), 8, 10)
        local = torch.cat(
            (
                primary[:, :, None],
                rows[:, :, 1:],
                z[:, 192:].reshape(-1, 8, 8),
                (rows[:, :, 4:] > 0).float(),
            ),
            dim=2,
        )
        coeff = self.target_context(state)[:, None, :] + 8 * self.target_skill[None]
        # The portable reference audit reproduces C++ accumulation exactly.
        if ordered:
            target = 2 * primary[:, None, :]
            for j in range(24):
                target = target + coeff[:, :, j, None] * local[:, None, :, j]
        else:
            target = 2 * primary[:, None, :] + torch.bmm(coeff, local.transpose(1, 2))
        target = target.masked_fill(~valid, -1e9)
        if not supervise:
            target = self.policy_targets(target, target_mask, current)
        return *result, target


@torch.no_grad()
def initialize(schemas, bases, config_width, device, seed):
    """Initialize exact identity on the old greedy and stochastic policies."""
    torch.manual_seed(seed)
    result = {}
    for key in sorted(schemas):
        torch.random.default_generator.manual_seed(spec_seed(key, seed))
        actor, crc = base_actor(bases[key], "cpu", schemas[key])
        model = Residual(
            actor.mu.numel(), actor.head.out_features, config_width, schemas[key]["schema_id"], FULL, crc
        )
        model.mode.copy_(torch.tensor([observation_mode(str(k)) for k in schemas[key]["features"]]))
        model.mu.copy_(actor.mu)
        model.inv.copy_(
            torch.from_numpy(residual_scale(schemas[key], actor.mu.numpy(), actor.inv.numpy()))
        )
        result[key] = model.dump()
    return result


def ablate(raw, *, history=True, mechanics=True, config=True, targets=True):
    model = Residual.load(raw)
    n, m, d, tag, flags, crc = model.header
    model.header = (
        n,
        m,
        d,
        tag,
        flags & (STUDENT | int(history) | 2 * int(mechanics) | 4 * int(config) | TARGETS * int(targets)),
        crc,
    )
    return raw if model.flags == flags else model.dump()


@torch.no_grad()
def cross(left, right, alpha=0.5):
    """Interpolate matching policies, including a migrated parent with no target labels."""
    a, b = Residual.load(left), Residual.load(right)
    check(
        0 <= alpha <= 1
        and a.header[:4] == b.header[:4]
        and a.header[5] == b.header[5]
        and (a.flags & ~TARGETS) == (b.flags & ~TARGETS),
        "incompatible parents or mixing fraction",
    )
    if alpha in (0, 1):
        return left if alpha == 0 else right
    for p, q in zip(a.parameters(), b.parameters()):
        p.lerp_(q, alpha)
    a.set_target_gate(
        torch.maximum(a.target_seen * bool(a.flags & TARGETS), b.target_seen * bool(b.flags & TARGETS))
    )
    return a.dump()


@torch.no_grad()
def mutate(raw, seed, rate=0.15, radius=0.3):
    """Mutate one or more action rows, preserving the shared trunk and critic."""
    check(0 < rate <= 1 and np.isfinite(radius) and radius > 0, "mutation parameters")
    rng = np.random.default_rng(seed)
    model = Residual.load(raw)
    m = model.header[1]
    count = max(1, rng.binomial(m, rate))
    for i in rng.choice(m, count, replace=False):
        # Bias mutations also reach rare actions with no active local features.
        model.output.bias[i] += float(rng.normal(0, radius / 4))
        cols = np.flatnonzero(rng.random(48) < rate)
        if cols.size:
            delta = rng.normal(0, radius / np.sqrt(cols.size), size=cols.size).astype("f4")
            model.output.weight[i, cols] += torch.from_numpy(delta)
        if model.flags & TARGETS and model.target_seen[i]:
            delta = rng.normal(0, radius / (8 * np.sqrt(24)), size=24).astype("f4")
            model.target_skill[i] += torch.from_numpy(delta)
    return model.dump()


def shared_digest(raw):
    """Stable hash of the shared encoder and skill-query parameters only."""
    import hashlib

    model = Residual.load(raw)
    return hashlib.sha256(
        b"".join(
            p.detach().numpy().astype("<f4", copy=False).tobytes() for p in model.shared.parameters()
        )
    ).hexdigest()
