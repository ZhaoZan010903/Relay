"""Compare masked PyTorch inference against the standalone C++20 head."""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from ...arena.engine import check
from .batch import extra_arrays
from .model import Residual


def compile_probe(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(Path(__file__).with_name("probe.cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


@torch.no_grad()
def compare(probe, raw, config, steps, device="cpu"):
    """Use one static configuration and all supplied rows including masked alternatives."""
    model = Residual.load(raw, device)
    n, m, d = model.header[:3]
    cfg = np.asarray(config, dtype="<f4")
    check(cfg.shape == (d,) and len(steps) > 0, "empty parity set or configuration")
    rows = np.empty(
        len(steps),
        dtype=[
            ("mask", "<u8"),
            ("x", "<f4", (n,)),
            ("z", "<f4", (256,)),
            ("hist", "<f4", (12, 8)),
            ("prior", "<f4", (m,)),
            ("m", "<f4", (128,)),
            ("target_mask", "u1", (m,)),
            ("current", "<i4"),
        ],
    )
    for k in ("mask", "x", "z", "hist", "prior"):
        rows[k] = steps[k][:, :m] if k == "prior" else steps[k]
    rows["m"], rows["target_mask"], rows["current"] = extra_arrays(steps, m)
    payload = struct.pack("<4I", len(rows), n, m, d) + cfg.tobytes() + rows.tobytes()
    with tempfile.TemporaryDirectory(dir=Path(probe).parent) as folder:
        file = Path(folder) / "head.bin"
        file.write_bytes(raw)
        result = subprocess.run(
            [str(Path(probe).resolve()), str(file)], input=payload, capture_output=True, check=True
        )
    cpp = np.frombuffer(result.stdout, dtype="<f4").reshape(len(rows), 9 * m + 1)
    legal = ((rows["mask"][:, None] >> np.arange(m, dtype="u8")) & 1).astype(bool)
    x, z, hist, prior, detail, slots, current = (
        torch.as_tensor(rows[k].copy(), device=device)
        for k in ("x", "z", "hist", "prior", "m", "target_mask", "current")
    )
    score, value, target = model(
        x,
        z,
        hist,
        torch.as_tensor(cfg, device=device).expand(len(rows), -1),
        prior,
        torch.as_tensor(legal, device=device),
        detail,
        slots,
        current.long(),
    )
    py = torch.cat((score, value[:, None], target.flatten(1)), dim=1).cpu().numpy()
    check(np.isfinite(cpp).all() and np.all(cpp[:, :m][~legal] == -1e9), "invalid C++ mask")
    check(np.array_equal(cpp[:, :m].argmax(1), py[:, :m].argmax(1)), "argmax mismatch")
    destinations = cpp[:, m + 1 :].reshape(-1, m, 8)
    valid = ((rows["target_mask"][:, :, None] >> np.arange(8)) & 1).astype(bool)
    check(np.all(destinations[~valid] == -1e9), "invalid C++ target mask")
    check(np.array_equal(destinations.argmax(2), target.argmax(2).cpu().numpy()), "cast mismatch")
    np.testing.assert_allclose(cpp, py, rtol=1e-5, atol=5e-5)
    diff = np.abs(cpp - py)
    return {
        "rows": len(rows),
        "logit_max_abs": float(diff[:, :m].max()),
        "value_max_abs": float(diff[:, m].max()),
        "target_max_abs": float(diff[:, m + 1 :].max()),
        "target_options": int(valid.sum()),
        "argmax_agreement": 1.0,
    }
