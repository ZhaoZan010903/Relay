"""Rebuild profile identities, split novelty and feature bytes after closure."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import zipfile
import numpy as np
from ..design import Scene, check, digest, identity, extra_characters, third


def verify_inputs(panel, plan):
    check(digest(panel / "static.json") == plan["static_hash"], "changed static schema")
    result = {}
    dry = plan["dry"]
    n = plan["features"]
    before = defaultdict(set)
    history = defaultdict(set)
    by_talent = defaultdict(set)
    by_gear = defaultdict(set)
    seen_vec = defaultdict(set)
    anchors = {}
    plus = Counter()
    for split in ("train", "dev", "test"):
        ground = split == "train"
        archive = nullcontext(None) if ground else zipfile.ZipFile(panel / (split + ".zip"))
        with archive as z:

            def raw(name, source=z, local=panel / "train"):
                safe = Path(name)
                check(not safe.is_absolute() and ".." not in safe.parts, "unexpected path")
                return source.read(name) if source is not None else (local / safe).read_bytes()

            if z is not None:
                check(len(z.namelist()) == len(set(z.namelist())), "ambiguous fixture names")
            manifest = json.loads(raw("manifest.json"))
            specs = manifest["specs"]
            check(set(specs) == set(plan["specs"]) and manifest["width"] == n, "profile set or width")
            stats = {}
            for k, rows in specs.items():
                cases = plan["scenarios"][split][k]
                registered = {r["scene"]["cid"]: r for r in cases}
                check(
                    len(registered) == len(cases) == len(rows)
                    and {v["id"] for v in rows} == set(registered),
                    "scenario registration " + k,
                )
                roles = Counter(r["kind"] for r in rows)
                if not dry:
                    size = plan.get("train_size", {}).get(k, 48)
                    check(size == 48 or (third(plan) and size == 48 + extra_characters(k)), "Sobol panel")
                    check(len(rows) == dict(train=size, dev=12, test=24)[split], "profile count")
                    kinds = dict(
                        train={"s1": 1, "anchor": 1, "pair": 14, "lhs": 16, "sobol": size - 32},
                        dev={"talent": 4, "joint": 4, "gear": 4},
                        test={"talent": 6, "joint": 6, "gear": 6, "low": 6},
                    )[split]
                    check(roles == kinds, "role composition")
                    if third(plan) and not ground:
                        wave_times = {r["scene"]["seconds"] for r in cases if r["scene"]["waves"]}
                        check(wave_times == {90, 180, 300}, "missing wave duration")
                pairs = set()
                vectors = set()
                previous_vectors = 0
                for r in rows:
                    cid = r["id"]
                    case = registered[cid]
                    scene = Scene.load(case["scene"])
                    check(
                        scene.spec == k and case["kind"] == r["kind"] and case["hero"] == r["hero"],
                        "scene pairing",
                    )
                    name = k + "/" + cid + ".simc"
                    check(
                        r["profile"] == name and sha256(raw(name)).hexdigest() == r["profile_sha256"],
                        "profile bytes",
                    )
                    check(r["profile_sha256"] not in history[k], "profile reused")
                    history[k].add(r["profile_sha256"])
                    values = np.asarray(r["static"], "<f4")
                    check(
                        values.shape == (n,)
                        and np.isfinite(values).all()
                        and values.tobytes() == raw(k + "/" + cid + ".f32"),
                        "condition vector",
                    )
                    vector = sha256(values.tobytes()).hexdigest()
                    if vector in seen_vec[k]:
                        previous_vectors += 1
                    vectors.add(vector)
                    a = identity(r["ranks"])
                    g = identity([r["items"], r["gear"], r["sets"], r["effects"]])
                    check(
                        (a, g) == (r["talent_sha256"], r["gear_sha256"])
                        and (a, g) not in before[k]
                        and (a, g) not in pairs,
                        "configuration leak",
                    )
                    pairs.add((a, g))
                    check(
                        (r["ilvl"] < plan["minimum"]) == (split == "test" and r["kind"] == "low"),
                        "equipment floor",
                    )
                    if not dry and not ground:
                        kind = r["kind"]
                        for novel, key, seen, pos in (
                            (kind in ("talent", "joint"), a, by_talent[k], 0),
                            (kind in ("gear", "joint", "low"), g, by_gear[k], 1),
                        ):
                            check(
                                (key not in seen) if novel else any(p[pos] == key for p in anchors[k]),
                                "holdout axis " + k + "/" + cid,
                            )
                if ground:
                    anchors[k] = pairs
                before[k].update(pairs)
                seen_vec[k].update(vectors)
                by_talent[k].update(p[0] for p in pairs)
                by_gear[k].update(p[1] for p in pairs)
                stats[k] = dict(
                    n=len(rows),
                    roles=dict(roles),
                    talents=len({a for a, b in pairs}),
                    equipment=len({b for a, b in pairs}),
                    vectors=len(vectors),
                    already_encoded=previous_vectors,
                    heroes=len({r["hero"] for r in rows}),
                    minimum=min(r["ilvl"] for r in rows),
                    maximum=max(r["ilvl"] for r in rows),
                )
                plus["rows"] += len(rows)
                plus["static_fields"] += len(rows) * n
                plus["repeated_vectors"] += previous_vectors
            result[split] = stats
    return dict(counts=dict(plus), splits=result)
