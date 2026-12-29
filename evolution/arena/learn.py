"""Hybrid optimizer for exported RLYACT01 policies, with masks from the real C++ simulator."""

from __future__ import annotations
import copy, struct, zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .engine import check


class Actor(nn.Module):
    """Keep the existing two ReLU layers and on-disk inference ABI."""

    def __init__(self, schema, device, hidden=(192, 128)):
        super().__init__()
        self.schema = schema
        n = len(schema["features"])
        m = len(schema["actions"])
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("inv", torch.ones(n))
        self.l1 = nn.Linear(n, hidden[0])
        self.l2 = nn.Linear(*hidden)
        self.head = nn.Linear(hidden[1], m)
        self.to(device)

    def encode(self, x):
        x = ((x - self.mu) * self.inv).clamp(-8, 8)
        return F.relu(self.l2(F.relu(self.l1(x))))

    def forward(self, x):
        return self.head(self.encode(x))

    @classmethod
    def load(cls, data, schema, device):
        if isinstance(data, Path):
            data = data.read_bytes()
        check(
            data[:8] == b"RLYACT01" and zlib.crc32(data[8:-4]) == int.from_bytes(data[-4:], "little"),
            "actor CRC",
        )
        n, a, b, m, tag, mixed = struct.unpack_from("<6I", data, 8)
        check(
            (n, m, tag, mixed) == (len(schema["features"]), len(schema["actions"]), schema["schema_id"], 0)
            and 0 < min(a, b) <= max(a, b) <= 256,
            "actor schema",
        )
        out = cls(schema, device, (a, b))
        pos = 32
        with torch.no_grad():
            for param in out.layout():
                size = param.numel()
                arr = np.frombuffer(data, "<f4", size, offset=pos).copy().reshape(param.shape)
                check(np.isfinite(arr).all(), "invalid weight")
                param.copy_(torch.from_numpy(arr))
                pos += size * 4
        check(pos + 4 == len(data), "actor length")
        return out

    def layout(self):
        yield self.mu
        yield self.inv
        for l in (self.l1, self.l2, self.head):
            yield l.bias
            yield l.weight.T

    @torch.no_grad()
    def dump(self):
        header = struct.pack(
            "<6I",
            self.mu.numel(),
            self.l1.out_features,
            self.l2.out_features,
            self.head.out_features,
            self.schema["schema_id"],
            0,
        )
        parts = [x.detach().contiguous().cpu().numpy().astype("<f4", copy=False) for x in self.layout()]
        check(all(np.isfinite(x).all() for x in parts), "nonfinite fit")
        payload = header + b"".join(x.tobytes() for x in parts)
        return b"RLYACT01" + payload + struct.pack("<I", zlib.crc32(payload))


def tensor(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=dev)


def fields(steps, m, dev):
    x = tensor(steps["x"].copy(), dev)
    a = tensor(steps["a"].astype(np.int64), dev)
    legal = tensor(((steps["mask"][:, None] >> np.arange(m, dtype=np.uint64)) & 1).astype(bool), dev)
    check(len(steps) > 0 and not np.any(steps["mask"] >> np.uint64(m)), "mask outside action catalog")
    return x, a, legal


def masked(z, legal):
    return z.masked_fill(~legal, -1e9)


def bootstrap(schema, teacher, device, epochs=34):
    """Initialize only from demonstrations at or above the experiment level floor."""
    net = Actor(schema, device)
    x, y, legal = fields(teacher, len(schema["actions"]), device)
    check(len(y) >= 48, "too few legal demonstrations")
    with torch.no_grad():
        net.mu.copy_(x.mean(0))
        net.inv.copy_(1 / x.std(0, unbiased=False).clamp(min=0.035))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-5)
    bs = min(2048, max(96, len(x) // 12))
    for ep in range(epochs):
        opt.param_groups[0]["lr"] = 0.003 * min(1.0, 0.12 + 3 * (epochs - ep) / epochs)
        for ix in torch.randperm(len(y), device=device).split(bs):
            loss = F.cross_entropy(masked(net(x[ix]), legal[ix]), y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
    with torch.no_grad():
        ok = torch.cat(
            [
                masked(net(x[s]), legal[s]).argmax(1) == y[s]
                for s in torch.arange(len(x), device=device).split(4096)
            ]
        )
        metric = float(ok.float().mean())
    return net.dump(), dict(accuracy=metric, labels=len(y), epochs=epochs)


def sample_steps(rows, n, rng):
    if len(rows) <= n:
        return rows
    return rows[np.sort(rng.choice(len(rows), n, replace=False))]


class Lesson:
    """An on-policy batch. Terminal advantage uses the corresponding greedy fight."""

    def __init__(self, actor, episodes, teacher, temperature, rng):
        dev = actor.mu.device
        m = actor.head.out_features
        traces = []
        wide = []
        branches = []
        deltas = []
        returns = []
        gameids = []
        offset = 0
        for exploratory, control in episodes:
            actions = exploratory.steps
            delta = (exploratory.score - control.score) / np.maximum(control.score, 1.0)
            counts = np.bincount(actions["id"], minlength=len(delta) + 1)[1:]
            ids = actions["id"] - 1
            traces.append(actions)
            # Each encounter has equal weight regardless of polling or duration.
            wide.append(1.0 / np.maximum(counts[ids], 1))
            returns.extend(delta.tolist())
            gameids.append(ids + offset)
            offset += len(delta)
            alt = control.steps
            ref = control.score[alt["id"] - 1]
            branches.append(alt)
            deltas.append((alt["q"] - ref) / np.maximum(ref, 1.0))
        rollout = np.concatenate(traces)
        self.x, self.a, self.legal = fields(rollout, m, dev)
        self.temp = float(temperature)
        self.old = tensor(rollout["lp"].copy(), dev)
        gain = np.asarray(returns)
        gain = np.clip(gain, -0.24, 0.24)
        adv = (gain - gain.mean()) / max(0.007, float(gain.std()))
        weights = np.concatenate(wide)
        self.weights = tensor((weights / weights.mean()).astype("f4"), dev)
        self.adv = tensor(adv[np.concatenate(gameids)].clip(-3, 3).astype("f4"), dev)
        self.gains = gain
        self.cf = np.concatenate(branches)
        self.ncf = len(self.cf)
        self.reward = np.concatenate(deltas)
        if self.ncf:
            self.cx, self.ca, self.cl = fields(self.cf, m, dev)
            self.cb = tensor(self.cf["b"].astype(np.int64), dev)
            self.cw = tensor(np.tanh(self.reward / 0.027).astype("f4"), dev)
        if teacher is None or len(teacher) < 10:
            self.tx = self.ta = self.tl = None
        else:
            self.tx, self.ta, self.tl = fields(sample_steps(teacher, 16000, rng), m, dev)
        with torch.no_grad():
            self.base = masked(actor(self.x) / self.temp, self.legal).log_softmax(1)
            lp = self.base.gather(1, self.a[:, None]).squeeze(1)
            self.lp_err = float((lp - self.old).abs().max())
            # Only used to check stochastic training. C++ greedy decisions and
            # independent SimC replays, never a Python argmax, determine promotion.
            check(self.lp_err < 0.08, ("unexpected behavior likelihoods", self.lp_err))


def indexed(z, j):
    return z.gather(1, j[:, None]).squeeze(1)


def optimize(parent, batch, dev, rng, *, bc_scale=0.18, intensity=1.0, steps=20):
    """Clipped on-policy update, one-action counterfactual ranking and a KL anchor."""
    net = copy.deepcopy(parent)
    # Large existing specializations can contain high-slope threshold neurons.
    # Freeze their first two layers, preserving the original learned boundaries.
    layers = [{"params": net.head.parameters(), "lr": 0.00027 * intensity}]
    for p in net.l1.parameters():
        p.requires_grad_(False)
    if net.l2.out_features >= 160:
        for p in net.l2.parameters():
            p.requires_grad_(False)
    else:
        layers.append({"params": net.l2.parameters(), "lr": 0.000045 * intensity})
    opt = torch.optim.Adam(layers)
    b = batch

    def ix(x, n):
        return torch.randint(len(x), (min(len(x), n),), device=dev)

    last = None
    for i in range(steps):
        j = ix(b.a, 2048)
        logp = masked(net(b.x[j]) / b.temp, b.legal[j]).log_softmax(1)
        ratio = (indexed(logp, b.a[j]) - b.old[j]).clamp(-7, 7).exp()
        adv = b.adv[j]
        pg = -(b.weights[j] * torch.minimum(ratio * adv, ratio.clamp(0.86, 1.14) * adv)).mean()
        kl = (b.base[j].exp() * (b.base[j] - logp)).sum(1).mean()
        cf = pg.new_zeros(())
        if b.ncf:
            jcf = ix(b.ca, 768)
            z = net(b.cx[jcf])
            gap = indexed(z, b.cb[jcf]) - indexed(z, b.ca[jcf])
            cf = (b.cw[jcf].abs() * F.softplus(-b.cw[jcf].sign() * gap * 0.5)).mean()
        bc = pg.new_zeros(())
        if b.tx is not None:
            jt = ix(b.ta, 1536)
            bc = F.cross_entropy(masked(net(b.tx[jt]), b.tl[jt]), b.ta[jt])
        loss = pg + 1.1 * kl + 0.21 * cf + bc_scale * bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        last = torch.stack([pg, kl, cf, bc]).detach()
    metrics = dict(zip(("ppo_loss", "kl", "ranking_loss", "teacher_loss"), last.cpu().tolist()))
    metrics.update(
        episodes=len(b.gains),
        policy_steps=len(b.a),
        counterfactuals=b.ncf,
        positive_branches=int((b.reward > 0).sum()),
        exploration_mean=float(b.gains.mean()),
        trace_error=b.lp_err,
        updates=steps,
        teacher_steps=len(b.ta) if b.ta is not None else 0,
    )
    return net, metrics


@torch.no_grad()
def corrections(actor, batch, rng, sigma, p_mutate, tries=1024):
    """Run a GPU tournament over sparse, state-conditioned output-head mutations.

    Score proposals on the *training* continuations and policy-gradient surrogate.
    SimC replays with new seeds make the actual selection.
    """
    m = actor.head.out_features
    d = actor.l2.out_features
    device = actor.mu.device
    b = batch
    n = min(3072, len(b.a))
    j = torch.randperm(len(b.a), device=device)[:n]
    hx = actor.encode(b.x[j])
    mask = b.legal[j]
    labels = b.a[j]
    base = masked(actor.head(hx) / b.temp, mask)
    rewards = b.adv[j] * b.weights[j]
    if b.ncf:
        cx = actor.encode(b.cx)
        logits = actor.head(cx)
        oldgap = (indexed(logits, b.cb) - indexed(logits, b.ca)) * 0.5
    if b.ta is not None:
        ti = torch.randperm(len(b.ta), device=device)[: min(2048, len(b.ta))]
        dx = actor.encode(b.tx[ti])
        target = b.ta[ti]
        dz = masked(actor.head(dx), b.tl[ti])
    # Proposals adjust one action either globally or on an existing hidden unit.
    ids = torch.randint(m, (tries,), device=device)
    col = torch.randint(d, (tries,), device=device)
    signs = torch.randint(2, (tries,), device=device).float() * 2 - 1
    if b.ncf:
        # Favor beneficial alternatives, while retaining a random population.
        idx = torch.multinomial(b.cw.abs() + 0.02, int(tries * 0.76), replacement=True)
        alt = torch.where(b.cw[idx] > 0, b.cb[idx], b.ca[idx])
        origin = torch.where(b.cw[idx] > 0, b.ca[idx], b.cb[idx])
        count = len(idx)
        pos = signs[:count] > 0
        ids[:count] = torch.where(pos, alt, origin)
        # Sample active coordinates without materializing a large dense batch.
        col[:count] = torch.multinomial((cx[idx] / (hx.mean(0) + 0.01)).clamp(0, 32) + 0.001, 1)[:, 0]
    scale = (hx.square().mean(0).sqrt().clamp_min(0.12))[col]
    biases = torch.rand(tries, device=device) < (0.12 + 0.21 * p_mutate)
    amplitude = signs * torch.exp(torch.rand(tries, device=device) * 2.5 - 1.25) * sigma

    def shift(h):
        return torch.where(biases[None], 1.0, (h[:, col] / scale).clamp(max=8)) * amplitude

    # Adjusted log probability using the exact rank-one softmax denominator.
    u = (shift(hx) / b.temp).clamp(-8, 8)
    weight = base.softmax(1)[:, ids]
    denom = torch.log1p((weight * u.expm1()).clamp_min(-0.99999))
    ratio = (u * (labels[:, None] == ids) - denom).clamp(-6, 6).exp()
    score = (
        torch.minimum(ratio * rewards[:, None], ratio.clamp(0.82, 1.18) * rewards[:, None])
        - rewards[:, None]
    ).mean(0)
    score -= (denom - weight * u).mean(0) * 0.14
    if b.ncf:
        unit = shift(cx) * 0.5
        gap = oldgap[:, None] + unit * ((b.cb[:, None] == ids).float() - (b.ca[:, None] == ids).float())
        imp = b.cw[:, None] * ((gap / 2).tanh() - (oldgap[:, None] / 2).tanh())
        score += imp.mean(0) * 0.35
    if b.ta is not None:
        v = shift(dx).clamp(-9, 9)
        denom = torch.log1p((dz.softmax(1)[:, ids] * v.expm1()).clamp_min(-0.99999))
        score += (v * (target[:, None] == ids) - denom).mean(0) * 0.14
    score -= amplitude.square() * 0.00003
    # Diverse elites: keep proposals on different actions and top random parent.
    best = torch.argsort(score, descending=True)
    rank = torch.stack(
        [
            ids.float(),
            torch.where(biases, -1, col).float(),
            torch.where(biases, amplitude, amplitude / scale),
            score,
        ],
        1,
    )
    arr = rank[best].cpu().numpy()
    check(np.isfinite(arr).all(), "mutation score")
    selected = []
    seen = set()
    for i, r in enumerate(arr):
        a, c, step, sc = r
        if int(a) in seen:
            continue
        seen.add(int(a))
        selected.append((int(a), int(c), float(step), float(sc)))
        if len(selected) == 6:
            break
    # Include a small stochastic mutation drawn outside the surrogate elite.
    raw = arr[rng.integers(max(1, tries // 64), max(2, int(tries * (0.15 + p_mutate * 0.4))))]
    selected.append((int(raw[0]), int(raw[1]), float(raw[2]), float(raw[3])))
    return selected


@torch.no_grad()
def population(
    raw,
    schema,
    episodes,
    teacher,
    temperature,
    seed,
    rate,
    radius,
    stale,
    device,
    *,
    size=7,
    tries=1536,
    updates=24,
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    parent = Actor.load(raw, schema, device)
    check(parent.dump() == raw, "unchanged actor must round-trip through the device")
    batch = Lesson(parent, episodes, teacher, temperature, rng)
    with torch.enable_grad():
        trained, info = optimize(
            parent,
            batch,
            device,
            rng,
            bc_scale=0.12 + 0.055 * min(4, stale),
            intensity=min(2.0, 0.6 + radius),
            steps=updates,
        )
    top = corrections(parent, batch, rng, radius, rate, tries)
    check(len(top) >= 2, "no viable mutations")
    info.update(proposals=tries, top_score=top[0][3], temperature=temperature)
    result = {}

    def add(label, net):
        data = net.dump()
        if data != raw and data not in result.values():
            result[label] = data

    def mutate(start, items, scale=1.0):
        net = copy.deepcopy(start)
        for a, c, step, _ in items:
            if c < 0:
                net.head.bias[a] += step * scale
            else:
                net.head.weight[a, c] += step * scale
        return net

    add("pg_cf", trained)
    add("rank1", mutate(parent, top[:1]))
    add("rank2", mutate(parent, top[1:2]))
    add("cross", mutate(trained, [t for t in top[:4] if rng.random() < rate] or top[:1], 0.7))
    add("blend", mutate(parent, top[:3], 0.65))
    add("explore", mutate(parent, [top[-1]], 1.0 + min(stale, 4) * 0.2))
    # Use policy interpolation instead of discrete per-scenario routing.
    mix = copy.deepcopy(parent)
    for current, learned in zip(mix.parameters(), trained.parameters()):
        current.lerp_(learned, 0.35)
    add("damped", mix)
    for i in range(12):
        if len(result) >= size:
            break
        items = [t for t in top if rng.random() < rate]
        add(f"mut{i}", mutate(parent, items or top[:1], float(rng.uniform(0.3, 1.65))))
    return dict(list(result.items())[:size]), info


def setup(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        check(torch.cuda.is_available(), "GPU requested but absent")
        torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    return torch.cuda.get_device_name() if device == "cuda" else "CPU"
