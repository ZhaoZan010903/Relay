"""Shared input-only ABI for model deployment and optional single-fight diagnostics."""

from __future__ import annotations

import struct

import numpy as np

MAGIC = b"RLYFRM03"


def pack_input(data, n, m, width, schema):
    pieces = [MAGIC, struct.pack("<5I", len(data), n, m, width, schema)]
    for config, trace, _, _, _ in data:
        config = np.asarray(config, "<f4")
        if config.shape != (width,) or not np.isfinite(config).all() or not len(trace):
            raise ValueError("invalid frame or configuration")
        pieces += [struct.pack("<I", len(trace)), config.tobytes()]
        # No actions, teacher targets, prior logits, rewards or sample IDs.
        blob = np.zeros(
            len(trace),
            dtype=[
                ("mask", "<u8"),
                ("x", "<f4", (n,)),
                ("z", "<f4", (256,)),
                ("hist", "<f4", (12, 8)),
                ("m", "<f4", (128,)),
                ("target_mask", "u1", (64,)),
                ("current", "<i4"),
            ],
        )
        for name in ("mask", "x", "z", "hist"):
            blob[name] = trace[name]
        if "target_mask" in trace.dtype.names:
            for name in ("m", "target_mask", "current"):
                blob[name] = trace[name]
        else:
            blob["current"] = -1
        pieces.append(blob.tobytes())
    return b"".join(pieces)
