"""Controls, paired-seed inference and conservative statistical classification."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.stats import t
from rotation_lab.statistics import paired_summary, plan, test_power, SCORE
from .design import CRITERIA, check


def verify_gate():
    f = CRITERIA
    check(
        SCORE
        == dict(
            min_gain=f["min_gain"],
            batches=f["batches"],
            family_error=f["alpha"],
            power=f["power"],
            min_pairs_per_batch=f["minimum_per_batch"],
        ),
        "existing fixed acceptance criteria changed",
    )


@lru_cache(maxsize=2048)
def required(sd, family):
    verify_gate()
    try:
        return int(plan(sd, family))
    except ValueError:
        # Explicitly beyond the protocol limit, never lower the target.
        return 5_000_001


def paired(ref, actor, starts, family, planned_sd, *, eligible=True, stride=1):
    """Use the exact pre-existing code for every new benchmark cell.

    Cells are newly registered generalization tests, never the previous
    fixed-profile qualification. Size and power are determined from dev only.
    """
    check(ref.shape == actor.shape and ref.ndim == 2 and ref.shape[0] == len(starts), "missing pairs")
    n = len(ref[0])
    needed = required(planned_sd, family)
    powered = n >= needed and len(starts) == CRITERIA["batches"]
    formal = bool(eligible and powered)
    batches = [
        [(seed + 1 + stride * (i - 1), float(a), float(b)) for i, (a, b) in enumerate(zip(r, p), 1)]
        for seed, r, p in zip(starts, ref, actor)
    ]
    s = paired_summary(batches, family, formal=formal)
    s.update(
        planned_sd=planned_sd,
        required_n=needed,
        per_batch=n,
        family=family,
        power=float(test_power(ref.size, planned_sd, family)),
        powered=bool(powered),
    )
    reasons = []
    if not eligible:
        reasons.append("exploratory")
    if n < CRITERIA["minimum_per_batch"]:
        reasons.append("size")
    if n < needed:
        reasons.append("power")
    if not s["tests"]["effect"]:
        reasons.append("effect")
    if not s["tests"]["batches_positive"]:
        reasons.append("replication")
    if not s["tests"]["lower_positive"]:
        reasons.append("lower_bound")
    s["reasons"] = reasons
    # Delta-method variance of the paired ratio of means. Kept distinct
    # from the project's one-sided test of paired raw DPS differences.
    s["variance"] = float(np.var(actor - ref * (1 + s["gain"]), ddof=1) / (ref.size * ref.mean() ** 2))
    return s


def aggregate(cells):
    if not cells:
        return None
    gains = np.array([s["gain"] for s in cells], float)
    var = np.array([s["variance"] for s in cells], float)
    expected = float(gains.mean())
    se = float(np.sqrt(var.sum()) / len(cells))
    total = sum(v**2 / (c["pairs"] - 1) for v, c in zip(var, cells))
    dof = float(var.sum() ** 2 / total) if total > 0 else 1.0
    half_width = se * float(t.isf(0.025, dof))
    between = float(gains.std(ddof=1)) if len(gains) > 1 else None
    return dict(
        cells=len(cells),
        gain=expected,
        worst=float(gains.min()),
        p10=float(np.quantile(gains, 0.1)),
        median=float(np.median(gains)),
        best=float(gains.max()),
        negative=int((gains < 0).sum()),
        drop_rate=float((gains < 0).mean()),
        spread=between,
        ci95=[expected - half_width, expected + half_width],
        pairs=sum(s["pairs"] for s in cells),
        formal=sum(bool(s["formal"]) for s in cells),
        passed=sum(bool(s["passed"]) for s in cells),
    )
