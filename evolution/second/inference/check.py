"""Post-freeze, training-only ABI audit. Never query or fit a policy on blind trials."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ..bridge.engine import DEST, dtype, legacy_dtype
from ..design import check, digest, read, save
from ..learner.batch import extra_arrays
from ..learner.model import FULL, TARGETS, Residual, base_actor
from ..simulate import load_bundle, locate
from .frame import pack_input

ROOT = Path(__file__).resolve().parents[3]
SRC = Path(__file__).parent
REFERENCE = ROOT / "combat_ai/policy.hpp"
FAST = DEST / "core/engine/player/relay_generic/policy.hpp"


def build(directory, fast):
    directory.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CXX", "g++")
    files = [
        SRC / "policy.hpp",
        SRC / "replay.cpp",
        SRC.parent / "learner/policy.hpp",
        FAST if fast else REFERENCE,
    ]
    flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
    if fast:
        flags += ["-DRELAY_SIMC_NATIVE_PRIOR", "-I" + str(FAST.parent)]
    source = (
        "".join(map(digest, files))
        + str(flags)
        + compiler
        + subprocess.check_output([compiler, "-dumpversion"]).decode().strip()
    )
    binary = directory / ("replay-" + sha256(source.encode()).hexdigest()[:18])
    if not binary.exists():
        tmp = binary.with_suffix(".tmp")
        subprocess.run(
            [compiler, *flags, str(SRC / "replay.cpp"), "-o", str(tmp)], check=True
        )
        tmp.replace(binary)
    return binary


def samples(f, k, st, manifest, n, limit):
    check(digest(f) == st["evidence"]["diverse"], "training trace changed")
    profiles = {item["id"]: item for item in manifest}
    data = defaultdict(list)
    with np.load(f, allow_pickle=False) as z:
        for j, (role, cid) in enumerate(z["keys"]):
            if role not in ("teacher", "dagger"):
                raise ValueError("invalid role")
            x = z["block" + str(j)]
            check(
                x.dtype in (dtype(n), legacy_dtype(n))
                and cid in st["scout"]
                and cid in profiles,
                "non-training inputs",
            )
            ids = x["label"] if role == "dagger" else x["a"]
            usable = np.flatnonzero(
                (ids >= 0) & ((x["mask"] & (x["mask"] - np.uint64(1))) != 0)
            )
            if not len(usable):
                continue
            pick = usable[
                np.linspace(0, len(usable) - 1, min(limit, len(usable)), dtype="i4")
            ]
            data[str(cid)].append(
                (x[pick], ids[pick], np.full(len(pick), int(role == "dagger")))
            )
    records = []
    for cid, parts in sorted(data.items()):
        r = profiles[cid]
        state, label, tag = [np.concatenate(col) for col in zip(*parts)]
        records.append((np.array(r["static"], "f4"), state, label, tag, r["hero"]))
    check(records, "empty inference audit " + k)
    return records


def quantile(a):
    return {
        label: float(value)
        for label, value in zip(
            ("p10", "p50", "p95", "p99"), np.quantile(a, [0.1, 0.5, 0.95, 0.99])
        )
    }


def execute(binary, folder, stream, total, m):
    job = subprocess.run(
        [str(binary), str(folder / "v1.rly"), str(folder / "v2.head")],
        input=stream,
        check=False,
        capture_output=True,
        timeout=120,
    )
    check(
        job.returncode == 0,
        f"invalid C++ policy output, exit {job.returncode} {job.stderr[:1024]!r}",
    )
    buf = np.frombuffer(
        job.stdout,
        dtype=[
            ("a", "<u4"),
            ("value", "<f4"),
            ("logits", "<f4", (m,)),
            ("ns", "<i8"),
            ("cast", "<i4"),
            ("target_logits", "<f4", (m, 8)),
        ],
    )
    check(
        len(buf) == total
        and np.isfinite(buf["logits"]).all()
        and np.isfinite(buf["target_logits"]).all()
        and np.min(buf["ns"]) > 0,
        "C++ output",
    )
    return buf


def ordered_affine(layer, x):
    """FP32 with the deployment graph's input order. No fused multiply/add."""
    check(x.ndim == 2 and x.dtype == torch.float32 and not x.is_cuda, "ordered CPU audit")
    out = layer.bias.unsqueeze(0).expand(len(x), -1).clone()
    for j, weights in enumerate(layer.weight.T.contiguous().unbind()):
        out.add_(x[:, j : j + 1] * weights)
    return out


def ordered_forward(actor, network, x, z, h, config, allowed, *detail):
    # Keep PyTorch's complete forward graph, change only the order of
    # summation in the individual affine layers of these private objects.
    with ExitStack() as stack:
        for module in (actor, network):
            for layer in module.modules():
                if isinstance(layer, torch.nn.Linear):
                    stack.enter_context(
                        patch.object(layer, "forward", partial(ordered_affine, layer))
                    )
        base = actor(x)
        return network(x, z, h, config, base, allowed, *detail, ordered=True)


def greedy_cast(scores, selected, choices, current):
    """Tie break as in SimC. Priority belongs to the current, legal enemy."""
    rows = np.arange(len(selected))
    bits = choices[rows, selected]
    legal = (bits[:, None] >> np.arange(8)) & 1
    logits = np.where(legal, scores[rows, selected], -np.inf)
    best = logits.argmax(1)
    tied = (current >= 0) & (logits[rows, current] == logits[rows, best])
    return np.where(bits == 0, -1, np.where(tied, current, best))


@torch.no_grad()
def inspect(
    run, panel, state, plan, manifest, k, models, report, folder, binaries, limit
):
    meta = plan["specs"][k]
    st = state["specs"][k]
    path = run / "actors" / (k + ".relay")
    check(digest(path) == report["specs"][k]["model"]["sha"], "exported actor digest")
    width = load_bundle(
        path,
        folder,
        protocol=state["protocol"],
        key=k,
        tag=meta["version"],
        base_digest=models[k]["v1.rly"],
        head_digest=models[k]["v2.head"],
    )
    actor, _ = base_actor(folder / "v1.rly", "cpu")
    network = Residual.load((folder / "v2.head").read_bytes())
    n, m, w, tag, flags, _ = network.header
    check(
        n == width and w == plan["features"] and flags in (FULL, FULL | TARGETS),
        "wrong deployed network dimensions",
    )
    data = samples(run / "replay" / k / "diverse.npz", k, st, manifest[k], n, limit)
    stream = pack_input(data, n, m, w, tag)
    xs = np.concatenate([v for _, v, _, _, _ in data])
    labels = np.concatenate([v for _, _, v, _, _ in data])
    kinds = np.concatenate([v for _, _, _, v, _ in data])
    cfg = np.concatenate(
        [np.repeat(a[None, :], len(v), axis=0) for a, v, _, _, _ in data]
    )
    x, z, h = [torch.from_numpy(xs[k].copy()) for k in ("x", "z", "hist")]
    legal = ((xs["mask"][:, None] >> np.arange(m, dtype="u8")) & 1).astype(bool)
    allowed = torch.from_numpy(legal)
    prior = actor(x)
    arrays = extra_arrays(xs, m)
    detail = tuple(torch.from_numpy(a.copy()) for a in arrays)
    _, slots, current = arrays
    scores, value, targets = network(
        x, z, h, torch.from_numpy(cfg), prior, allowed, *detail
    )
    selected = scores.argmax(1).numpy()
    cast = greedy_cast(targets.numpy(), selected, slots, current)
    first = prior.masked_fill(~allowed, -torch.inf).argmax(1).numpy()
    outputs = [execute(b, folder, stream, len(xs), m) for b in binaries]
    ref = outputs[0]
    error = float(np.abs(ref["logits"] - scores.numpy()).max())
    value_error = float(np.abs(ref["value"] - value.numpy()).max())
    target_error = float(np.abs(ref["target_logits"] - targets.numpy()).max())
    match = np.array_equal(ref["a"], selected)
    other = np.array_equal(outputs[1]["logits"], ref["logits"]) and np.array_equal(
        outputs[1]["value"], ref["value"]
    )
    other = other and all(
        np.array_equal(outputs[1][f], ref[f]) for f in ("a", "cast", "target_logits")
    )
    check(
        other,
        k + " C++ variants disagree",
    )
    check(
        legal[np.arange(len(ref)), ref["a"]].all()
        and np.all(ref["logits"][~legal] == -1e9),
        "invalid action",
    )
    permitted = ((slots[:, :, None] >> np.arange(8)) & 1).astype(bool)
    chosen = slots[np.arange(len(xs)), ref["a"]]
    check(
        np.all(ref["target_logits"][~permitted] == -1e9)
        and np.all((ref["cast"] >= -1) & (ref["cast"] < 8))
        and np.all((chosen == 0) == (ref["cast"] == -1))
        and np.all((chosen == 0) | (((chosen >> np.maximum(0, ref["cast"])) & 1) != 0)),
        "invalid cast destination",
    )
    serial, serial_value, serial_t = ordered_forward(
        actor, network, x, z, h, torch.from_numpy(cfg), allowed, *detail
    )
    np.testing.assert_array_equal(
        ref["logits"], serial.numpy(), err_msg=k + " ordered logits"
    )
    np.testing.assert_array_equal(
        ref["value"], serial_value.numpy(), err_msg=k + " ordered value"
    )
    np.testing.assert_array_equal(
        ref["a"], serial.argmax(1).numpy(), err_msg=k + " ordered choice"
    )
    np.testing.assert_array_equal(
        ref["target_logits"], serial_t.numpy(), err_msg=k + " ordered destination scores"
    )
    np.testing.assert_array_equal(
        ref["cast"],
        greedy_cast(serial_t.numpy(), ref["a"], slots, current),
        err_msg=k + " ordered cast",
    )
    # Also retain the original BLAS tolerance as a separate diagnostic.
    close = np.isclose(ref["logits"], scores.numpy(), rtol=0.000025, atol=0.0001)
    close_v = np.isclose(ref["value"], value.numpy(), rtol=0.000025, atol=0.0001)
    close_t = np.isclose(
        ref["target_logits"], targets.numpy(), rtol=0.000025, atol=0.0001
    )
    check(
        np.isfinite(scores.numpy()).all()
        and np.isfinite(value.numpy()).all()
        and np.isfinite(targets.numpy()).all(),
        "non-finite BLAS",
    )
    if not match:
        pos = ref["a"] != selected
        # A numerical near tie must be recorded, never counted as parity.
        gap = scores.numpy()[pos, selected[pos]] - scores.numpy()[pos, ref["a"][pos]]
        check(
            float(np.max(gap)) <= 2 * error + 1e-7,
            "C++ choices outside floating-point tolerance",
        )
    by_source = {}
    expected_cast = (
        np.where(kinds, xs["label_cast"], xs["cast"])
        if "cast" in xs.dtype.names
        else np.full(len(xs), -1)
    )
    options = slots[np.arange(len(xs)), labels]
    directed = (expected_cast >= 0) & ((options & (options - 1)) != 0)
    predicted_cast = greedy_cast(ref["target_logits"], labels, slots, current)
    for i, origin in enumerate(("teacher", "dagger")):
        filt = kinds == i
        if not filt.any():
            continue
        by_source[origin] = {
            "n": int(filt.sum()),
            "v1": int((first[filt] == labels[filt]).sum()),
            "v2": int((ref["a"][filt] == labels[filt]).sum()),
            "target_labels": int((filt & directed).sum()),
            "target_matches": int(
                (filt & directed & (predicted_cast == expected_cast)).sum()
            ),
            "joint_matches": int(
                (
                    filt
                    & directed
                    & (ref["a"] == labels)
                    & (ref["cast"] == expected_cast)
                ).sum()
            ),
        }
    return {
        "spec": k,
        "engine": meta["group"],
        "network": digest(path),
        "rows": len(xs),
        "configs": len(data),
        "heroes": len({v[-1] for v in data}),
        "bytes": path.stat().st_size,
        "max_score_error": error,
        "max_value_error": value_error,
        "max_target_error": target_error,
        "masked": int((~legal).sum()),
        "illegal": 0,
        "choices_changed": int((ref["a"] != first).sum()),
        "python_disagreements": int((ref["a"] != selected).sum()),
        "python_target_disagreements": int(
            ((ref["a"] == selected) & (ref["cast"] != cast)).sum()
        ),
        "target_options": int(permitted.sum()),
        "target_labels": int(directed.sum()),
        "target_enabled": bool(flags & TARGETS),
        "bitwise_cpp": other,
        "ordered_exact": True,
        "blas_score_outliers": int(np.count_nonzero(~close)),
        "blas_value_outliers": int(np.count_nonzero(~close_v)),
        "blas_target_outliers": int(np.count_nonzero(~close_t)),
        "legal_scores": int(legal.sum()),
        "imitation": by_source,
        "portable_us": quantile(ref["ns"] / 1000),
        "wide_us": quantile(outputs[1]["ns"] / 1000),
        "stream": sha256(stream).hexdigest(),
        "weights": report["specs"][k]["model"]["weights"],
    }


def check_all(root, folder, limit=12):
    panel, run, s = locate(root)
    plan = read(panel / "protocol.json")
    check(len(plan["specs"]) == len(s["specs"]) and 1 <= limit <= 512, "coverage")
    check(read(root / "verified.json")["protocol"] == s["protocol"], "audit required")
    manifest = read(panel / "train/manifest.json")["specs"]
    report = read(run / "results.json")
    models = read(run / "test.lock.json")["models"]
    torch.set_num_threads(1)
    binaries = [build(ROOT / "build/third-inference", mode) for mode in (False, True)]
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(dir=folder) as work:
        for k in sorted(plan["specs"]):
            record = inspect(
                run,
                panel,
                s,
                plan,
                manifest,
                k,
                models,
                report,
                Path(work),
                binaries,
                limit,
            )
            result[k] = record
            print(
                k,
                record["rows"],
                record["choices_changed"],
                record["python_disagreements"],
                flush=True,
            )
    summary = {
        f: sum(r[f] for r in result.values())
        for f in (
            "rows",
            "configs",
            "masked",
            "illegal",
            "python_disagreements",
            "python_target_disagreements",
            "target_options",
            "target_labels",
            "choices_changed",
            "blas_score_outliers",
            "blas_value_outliers",
            "blas_target_outliers",
            "legal_scores",
        )
    }
    for key in ("portable_us", "wide_us"):
        summary[key] = {
            q: float(np.median([r[key][q] for r in result.values()]))
            for q in ("p50", "p95")
        }
    for key in ("max_value_error", "max_score_error", "max_target_error"):
        summary[key] = max(r[key] for r in result.values())
    out = {
        "provenance": "TRAIN observations after evaluation closure; no optimization or scoring",
        "protocol": s["protocol"],
        "dry": plan["dry"],
        "headers": [digest(h) for h in (REFERENCE, FAST)],
        "binaries": [digest(f) for f in binaries],
        "limit": limit,
        "ordered_exact": all(r["ordered_exact"] for r in result.values()),
        "blas_diagnostic": dict(atol=0.0001, rtol=0.000025),
        "records": result,
        "summary": summary,
    }
    save(folder / "inference.json", out)
    print("TOTAL", summary)
    return out


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    arg.add_argument("--out", type=Path)
    arg.add_argument("--limit", type=int, default=12)
    a = arg.parse_args()
    check_all(a.root, a.out or a.root / "review", a.limit)
