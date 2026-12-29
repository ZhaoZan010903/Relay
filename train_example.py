"""Run a tiny supervised update on real, pre-encoded training frames. No simulator."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

import numpy as np
import torch

from evolution.second.bridge.engine import Result, dtype
from evolution.second.learner import Episode, fit_specialists
from evolution.second.learner.model import Residual


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    spec = "shaman_enhancement"
    entry = json.loads((root / "index.json").read_bytes())["models"][spec]
    with ZipFile(root / "actors" / (spec + ".relay")) as archive:
        base, head = (archive.read(name) for name in ("v1.rly", "v2.head"))
    for name, raw in (("v1.rly", base), ("v2.head", head)):
        if hashlib.sha256(raw).hexdigest() != entry["parts"][name]:
            raise ValueError(f"Weight checksum mismatch for {name}")

    # The batch has teacher labels, no stored policy scores or future events.
    with np.load(root / "examples/shaman_bc.npz", allow_pickle=False) as data:
        rows = np.zeros(len(data["a"]), dtype=dtype(entry["features"]))
        config = data["config"]
        for field in ("x", "z", "hist", "mask", "m", "current", "target_mask", "a", "cast"):
            rows[field] = data[field]
    teacher = Result(score=np.empty(0), cpu=0, time=0, steps=rows)
    batch = Episode(config, teacher=teacher, base=base)
    updated, metrics = fit_specialists(
        {spec: head}, {spec: [batch]}, "cpu", seed=17, steps=4, batch_size=32
    )
    Residual.load(updated[spec])
    if updated[spec] == head:
        raise RuntimeError("No update was applied")
    print(f"{spec}  teacher_frames={metrics['teacher_steps']}  updates={metrics['updates']}"
          f"  loss={metrics['specs'][spec]['teacher_loss']:.4f}  weights_changed=yes")


if __name__ == "__main__":
    main()
