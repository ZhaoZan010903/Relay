"""Post-closure analysis of decision frames and actual events from matched blind runs."""

from __future__ import annotations

from collections import defaultdict
import struct

import numpy as np

from ..design import check, read, digest
from ..mechanics.summary import SPECIALIZED, summarize


def policy_details(model, names):
    """Read just the verified policy header and the per-skill target gate."""
    blob = model.read_bytes()
    check(blob[:8] in (b"RLYV2R02", b"RLYV3R01"), "unknown policy")
    _, width, _, _, flags, _ = struct.unpack_from("<6I", blob, 8)
    check(width == len(names) and flags in (7, 23), "unexpected actor header")
    selected = []
    if flags & 16:
        check(blob.startswith(b"RLYV3R01"), "invalid aim ABI")
        active = np.frombuffer(blob[-4 * width - 4:-4], dtype="<f4")
        check(np.isin(active, [0, 1]).all(), "unexpected aim gate")
        selected = [name for name, flag in zip(names, active) if flag]
        check(selected and not any(n.startswith("target_") for n in selected), "invalid target skill")
    return dict(head=blob[:8].decode(), direct_skills=selected)


def inspect(root, run, state, data):
    """Core KPIs use equal case weights elsewhere. Events here pool fights by actual exposure."""
    check(state["phase"] in ("complete", "partial") and data["proof"]["valid"], "closed audit only")
    matrix_path = run / "test.lock.json"
    check(digest(matrix_path) == state["test_lock"], "unverified test matrix")
    matrix = read(matrix_path)
    items = matrix["entries"]
    bank = defaultdict(lambda: defaultdict(list))
    tags = defaultdict(list)
    # The raw counters are retained in all per-case shards. Only pool columns
    # with a validated spec-specific interpretation for the public overview.
    count = 0
    for receipt in state["test_receipts"]:
        shard = run / receipt["path"]
        check(digest(shard) == receipt["sha"] and count == receipt["begin"], "changed event shard")
        with np.load(shard, allow_pickle=False) as f:
            for e in items[receipt["begin"]:receipt["end"]]:
                k = e["key"]
                check(count == e["id"], "reordered events")
                count += 1
                if k not in SPECIALIZED:
                    continue
                events = f[str(e["id"]) + "_mechanism"]
                runs = f[str(e["id"]) + "_arms"]
                for role in ("v2", "previous", "proposal"):
                    if role not in e["arms"]:
                        continue
                    # Aliased heads use the actual simulator call, not their
                    # position in the nominal arm list.
                    col = e["index"][e["arms"].index(role)]
                    mask = runs[:, 1] == col
                    check(np.array_equal(np.sort(runs[mask, 0]), np.arange(len(e["seeds"]))),
                          "missing counter batch")
                    sample = events[mask].reshape(-1, 64)
                    check(len(sample) == e["n"] * len(e["seeds"]), "missing combat counters")
                    bank[k][role].append(sample)
                tags[k].append(e["scene"])
    check(count == state["test_done"], "incomplete counters")
    for k, summary in data["specs"].items():
        names = read(root / "panel/bases" / k / "schema.json")["actions"]
        information = {
            role: policy_details(run / "models" / k / (role + ".head"), names)
            for role in ("v2", "previous", "proposal") if role + ".head" in matrix["models"][k]
        }
        summary["heads"] = information
        summary["aim_enabled"] = bool(information["v2"]["direct_skills"])
        summary["supervision"] = data["proof"]["exposure"]["specs"][k]["aim"]
        if k not in bank:
            continue
        groups = {}
        for label, test in (("all", lambda x: True), ("waves", lambda x: bool(x["waves"])),
                            ("takeover", lambda x: x["takeover"] > 0),
                            ("single", lambda x: x["n"] == 1 and not x["waves"]),
                            ("multi", lambda x: x["n"] > 1 and not x["waves"])):
            selection = [i for i, scene in enumerate(tags[k]) if test(scene)]
            if not selection:
                continue
            info = {role: summarize(np.concatenate([blocks[i] for i in selection]), k)
                    for role, blocks in bank[k].items()}
            check(len({p["fights"] for p in info.values()}) == 1, "unmatched events")
            groups[label] = info
        check(groups["all"]["v2"]["fights"] == summary["all"]["pairs"], "wrong event total")
        summary["mechanisms"] = groups
    return data
