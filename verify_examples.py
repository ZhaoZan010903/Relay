"""Check the released frames against the Python and C++ implementations."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch

from evolution.second.inference.check import execute, greedy_cast
from evolution.second.learner.model import Residual, base_actor


ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def verify(build):
    torch.set_num_threads(1)
    entries = json.loads((ROOT / "index.json").read_bytes())["models"]
    frozen = json.loads((ROOT / "results/training-source.json").read_bytes())
    for path, digest in frozen.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training source changed: {path}")
    total = 0
    for key, entry in entries.items():
        folder = build / "models" / key
        raw = (ROOT / "examples" / (key + ".frame")).read_bytes()
        configs, width, actions, cfg, tag, rows = struct.unpack_from("<6I", raw, 8)
        if (raw[:8], configs, cfg, tag, width, actions) != (
            b"RLYFRM03", 1, 656, entry["schema_id"], entry["features"], entry["actions"]
        ):
            raise ValueError(f"Schema mismatch: {key}")
        config = np.frombuffer(raw, dtype="<f4", offset=32, count=cfg).copy()
        obs = np.frombuffer(raw, offset=32 + 4 * cfg, dtype=[
            ("mask", "<u8"), ("x", "<f4", (width,)), ("z", "<f4", (256,)),
            ("hist", "<f4", (12, 8)), ("m", "<f4", (128,)),
            ("slots", "u1", (64,)), ("current", "<i4")
        ])
        base, _ = base_actor(folder / "v1.rly", "cpu")
        model = Residual.load((folder / "v2.head").read_bytes())
        x, z, hist, m = (torch.from_numpy(obs[n].copy()) for n in ("x", "z", "hist", "m"))
        legal = torch.from_numpy(((obs["mask"][:, None] >> np.arange(actions, dtype="u8")) & 1) > 0)
        slots, current = obs["slots"][:, :actions].copy(), obs["current"].astype("i8")
        scores, _, targets = model(
            x, z, hist, torch.from_numpy(config).expand(rows, -1), base(x), legal, m,
            torch.from_numpy(slots), torch.from_numpy(current),
        )
        selected = scores.argmax(1).numpy()
        cast = greedy_cast(targets.numpy(), selected, slots, current)
        cpp = execute(build / "relay_replay", folder, raw, rows, actions)
        np.testing.assert_array_equal(cpp["a"], selected, err_msg=key)
        np.testing.assert_array_equal(cpp["cast"], cast, err_msg=key)
        total += rows
    print(f"Verified {len(frozen)} training files and {total} action/target pairs for {len(entries)} specs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path, default=ROOT / "build")
    verify(cli.parse_args().build.resolve())
