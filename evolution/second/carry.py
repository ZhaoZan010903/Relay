"""Build a continuation input without reading prior validation or blind scores.

Only the previously frozen submission and supervised examples from its TRAIN
reservoir can be transferred. Fitting remains opt-in on a new campaign.
"""

from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import re
import numpy as np
from .design import atomic, check, digest, files_at, identity, read, save, DEV_ARMS, RANGES, third, protocol_valid
from .runtime import compact_npz
from .sampling.lineage import parent_files, manifests, exclusions, reject_reuse, check_ordinal
from .bridge.engine import dtype, legacy_dtype


def migrate_observations(a, width):
    """Legacy decisions are skill-only. Never guess their intended targets.

    Keep single-enemy frames from the older bridge. On a multi-enemy step
    the old teacher could aim at a different enemy without a retarget.
    Zero mechanism values are placeholders, not measured poison timers.
    """
    if a.dtype == dtype(width):
        return a
    check(a.dtype == legacy_dtype(width), "unknown supervision layout")
    a = a[a["z"][:, 5] == 1]
    b = np.zeros(len(a), dtype=dtype(width))
    for field in a.dtype.names:
        b[field] = a[field]
    for field in ("cast", "label_cast", "current", "entity"):
        b[field].fill(-1)
    return b


def keep_steps(a, role, count, rng):
    """Keep at least 75% uniform. Give rare labels and expert corrections a chance."""
    if count >= len(a):
        return a.copy()
    label = a["a"] if role == "teacher" else a["label"]
    _, inverse, counts = np.unique(label, return_counts=True, return_inverse=True)
    priority = 1.0 / np.sqrt(counts[inverse])
    if role == "dagger":
        priority *= np.where(label != a["a"], 2.0, 1.0)
    reserve = int(count) // 4
    normal = rng.choice(len(a), size=int(count) - reserve, replace=False)
    if not reserve:
        return a[np.sort(normal)].copy()
    priority[normal] = 0
    selected = rng.choice(len(a), size=reserve, replace=False, p=priority / priority.sum())
    return a[np.sort(np.r_[normal, selected])].copy()


def older_steps(source, width, features, cap, rng):
    """Replay a bounded sample of earlier waves, retaining each original tag."""
    if not cap or source is None:
        return []
    path, meta, excluded = source
    check(digest(path) == meta["sha"], "changed older supervision")
    with np.load(path, allow_pickle=False) as history:
        steps = history["steps"]
        start = history["offsets"]
        inputs = history["inputs"]
        tags = history["tags"]
    check(
        steps.dtype in (legacy_dtype(width), dtype(width))
        and len(steps) == meta["rows"] == start[-1]
        and len(tags) == meta["groups"] == len(start) - 1
        and start[0] == 0
        and np.all(np.diff(start) > 0)
        and inputs.shape == (len(tags), features)
        and np.isfinite(inputs).all()
        and not any(steps[f].any() for f in ("b", "lp", "target", "q", "value")),
        "invalid older memory",
    )
    pick = np.sort(rng.choice(len(steps), size=min(cap, len(steps)), replace=False))
    groups = np.searchsorted(start[1:], pick, side="right")
    out = []
    for j in np.unique(groups):
        tag = tuple(map(str, tags[j]))
        role, cid, profile, vector = tag
        check(
            role in ("teacher", "dagger")
            and cid.startswith("train_")
            and profile not in excluded["protected_profiles"]
            and vector not in excluded["protected_vectors"],
            "historical holdout",
        )
        chosen = migrate_observations(steps[pick[groups == j]], width)
        if not len(chosen):
            continue
        label = chosen["a"] if role == "teacher" else chosen["label"]
        check(
            np.all((label >= 0) & (label < 64))
            and np.all((chosen["mask"] >> label.astype("u8")) & np.uint64(1)),
            "nonlegal older label",
        )
        out.append((tag, inputs[j], chosen))
    return out


def reservoir(sources, old, path, width, features, nonce, cap, *, earlier=None):
    """Downsample across kits and recency. Keep no rollout scores or log probabilities."""
    blocks = []
    legacy = excluded = 0
    rows = {r["id"]: r for r in old}
    for file in sources:
        with np.load(file, allow_pickle=False) as f:
            for j, (role, cid) in enumerate(f["keys"]):
                role, cid = str(role), str(cid)
                check(role in ("teacher", "dagger") and cid in rows, "non-training origin")
                a = f[f"block{j}"]
                check(a.ndim == 1 and len(a) > 0, "historical ABI")
                if a.dtype == legacy_dtype(width):
                    legacy += len(a)
                length = len(a)
                a = migrate_observations(a, width)
                excluded += length - len(a)
                if not len(a):
                    continue
                b = rows[cid]
                label = a["a"] if role == "teacher" else a["label"]
                check(
                    np.min(label) >= 0
                    and np.max(label) < 64
                    and np.all((a["mask"] >> label.astype("u8")) & np.uint64(1)),
                    "invalid supervised label",
                )
                blocks.append((role, b, a))
    check(blocks and len(blocks) <= cap, "supervised archive size")
    # One observation per block, then proportional to the square root of
    # available observations. Dense rolling queues cannot starve short fights.
    rng = np.random.default_rng(nonce)
    retained = older_steps(earlier, width, features, min(cap // 4, cap - len(blocks)), rng)
    rows_older = sum(len(steps) for _, _, steps in retained)
    cap -= rows_older
    sizes = np.array([len(a) for name, b, a in blocks])
    count = np.ones(len(sizes), dtype=int)
    while count.sum() < min(cap, sizes.sum()):
        prob = np.where(count < sizes, np.sqrt(sizes), 0.0)
        pick = rng.choice(
            len(sizes),
            size=min(int(cap - count.sum()), int((count < sizes).sum())),
            p=prob / prob.sum(),
            replace=False,
        )
        count[pick] += 1
    tags = []
    vectors = []
    traces = []
    for ix, (role, b, a) in enumerate(blocks):
        part = keep_steps(a, role, count[ix], rng)
        # Explicitly discard stale policy/value/advantage information.
        for field in ("b", "q", "lp", "target", "value", "target_scores"):
            part[field].fill(0)
        if role == "teacher":
            part["label"] = -1
            part["label_cast"] = -1
            part["prior"].fill(0)
        tags.append((role, b["id"], b["profile_sha256"], identity(b["static"])))
        vectors.append(np.asarray(b["static"], dtype="f4"))
        traces.append(part)
    for tag, vector, part in retained:
        tags.append(tag)
        vectors.append(vector)
        traces.append(part)
    count = np.array([len(v) for v in traces], dtype=int)
    x = np.stack(vectors)
    check(x.shape == (len(tags), features) and np.isfinite(x).all(), "historical static configuration")
    compact_npz(
        path,
        tags=np.array(tags, dtype="U72"),
        inputs=x,
        offsets=np.r_[0, np.cumsum(count)],
        steps=np.concatenate(traces),
    )
    return dict(
        groups=len(tags),
        source_legacy_rows=legacy,
        excluded_ambiguous_rows=excluded,
        older_rows=rows_older,
        sampling="uniform_plus_bounded_rare_corrective",
        rows=int(count.sum()),
        sha=digest(path),
        teacher=int(sum(n for n, tag in zip(count, tags) if tag[0] == "teacher")),
        dagger=int(sum(n for n, tag in zip(count, tags) if tag[0] == "dagger")),
    )


def inherit(parent: Path, panel: Path, *, cap=768):
    """Bind a fresh panel to a parent without altering the parent, its data or any score."""
    plan = read(panel / "protocol.json")
    dry = plan["dry"]
    check(protocol_valid(plan) and plan["protocol"] == 5 and 128 <= cap <= 4096, "unexpected protocol")
    old, prev, run, state = parent_files(parent, dry=dry)
    upgraded = third(plan) and not third(prev)
    check(protocol_valid(prev), "unverified parent protocol")
    check(
        all(
            plan[key] == prev[key]
            for key in (
                "game",
                "commit",
                "minimum",
                "features",
                "static_hash",
                "gate",
            )
        ),
        "incompatible SimC, feature, gate or equipment settings",
    )
    check(
        (upgraded and set(plan["engines"]) == set(prev["engines"]))
        or (plan["engines"] == prev["engines"] and plan["architecture"] == prev["architecture"]),
        "unsanctioned binary or architecture change",
    )
    check(plan["specs"].keys() == prev["specs"].keys(), "cross-campaign roster changed")
    prior = exclusions(parent, dry=dry)
    old_rows = read(old / "train/manifest.json")["specs"]
    incoming = manifests(panel, plan)
    for k in plan["specs"]:
        reject_reuse({s: v[k] for s, v in incoming.items()}, prior[k], dry=dry)
    ancestors = prev.get("lineage", {}).get("ancestors", []) + [prev["nonce"]]
    locked = read(run / "test.lock.json")["models"]
    if not dry:
        check_ordinal(plan["nonce"], ancestors)
    check(
        state["next_seed"] + 200_000_000 < RANGES["smoke" if dry else "train"][1],
        "insufficient remaining training seed space",
    )
    evidence = {}
    for k, info in sorted(plan["specs"].items()):
        folder = panel / "bases" / k
        check(
            digest(old / "bases" / k / "schema.json") == digest(folder / "schema.json"), "schema changed"
        )
        st = state["specs"][k]
        hashes = {}
        for source, dest in (("v1.rly", "v1.rly"), ("v2.head", "previous.head")):
            actor = run / "models" / k / source
            chk = digest(actor)
            check(chk == st["files"][source] == locked[k][source], "submitted weight was changed")
            target = folder / dest
            check(
                not target.exists() or digest(target) == chk, "previous policy uses a different baseline"
            )
            atomic(target, actor.read_bytes())
            hashes[dest] = chk
        record = st["evidence"]
        last = sorted((n for n in record if re.fullmatch("dagger[0-9]+", n)), key=lambda x: int(x[6:]))
        use = ["s1", "diverse", *last[-2:]]
        traces = [run / "replay" / k / (n + ".npz") for n in use]
        check(all(digest(f) == record[f.stem] for f in traces), "training replay changed")
        nonce = int.from_bytes(sha256(f"{k}/{plan['nonce']}".encode()).digest()[:8], "little")
        earlier = None
        if "lineage" in prev:
            earlier = (
                old / "bases" / k / "supervised.npz",
                prev["lineage"]["records"][k]["memory"],
                prior[k],
            )
        a = reservoir(
            traces,
            old_rows[k],
            folder / "supervised.npz",
            len(read(folder / "schema.json")["features"]),
            plan["features"],
            nonce,
            cap,
            earlier=earlier,
        )
        evidence[k] = dict(
            actors=hashes,
            memory=a,
            archives={name: record[name] for name in use},
            parent_choice=st["dev"]["chosen"],
        )
    save(panel / "exclude.json", prior)
    plan.update(
        protocol=6,
        dev_arms=[*DEV_ARMS, "previous"],
        blind_arms=[*plan["blind_arms"], "previous", "proposal"],
        compare_proposal=True,
        lineage=dict(
            parent=state["protocol"],
            source_architecture=prev["architecture"],
            source_engines=prev["engines"],
            migration="skill_only_single_target" if upgraded else "unchanged",
            ancestors=ancestors,
            exclusions=digest(panel / "exclude.json"),
            training_start=state["next_seed"] + 100,
            records=evidence,
        ),
    )
    plan["base_hash"] = identity(files_at(panel / "bases"))
    save(panel / "protocol.json", plan)
    atomic(panel / "protocol.sha256", (digest(panel / "protocol.json") + "\n").encode())
    return plan


def bind_pilot(panel: Path, pilot: Path):
    """Exercise the same migration on TRAIN-only fixtures. Never import smoke weights."""
    source = read(panel / "protocol.json")
    target = read(pilot / "protocol.json")
    check(protocol_valid(source) and source["protocol"] == 6 and not source["dry"]
          and protocol_valid(target) and target["protocol"] == 5 and target["dry"]
          and all(source[k] == target[k] for k in
                  ("nonce", "game", "commit", "minimum", "static_hash", "architecture"))
          and source["sampling"]["audit"] == target["sampling"]["audit"]
          and target["sampling"]["school"] == "dry_train_only", "unexpected rehearsal panel")
    record = source["lineage"]
    blocked = read(panel / "exclude.json")
    check(digest(panel / "exclude.json") == record["exclusions"], "parent exclusion changed")
    roles = sorted(target["specs"])
    for k in roles:
        src, dst = (d / "bases" / k for d in (panel, pilot))
        group = target["specs"][k]["group"]
        check(source["specs"][k] == target["specs"][k]
              and source["engines"][group] == target["engines"][group]
              and digest(src / "schema.json") == digest(dst / "schema.json"), "pilot model mismatch")
        proof = record["records"][k]
        for name, sha in {**proof["actors"], "supervised.npz": proof["memory"]["sha"]}.items():
            check(name in ("previous.head", "v1.rly", "supervised.npz")
                  and digest(src / name) == sha, "pilot transfer changed")
            atomic(dst / name, (src / name).read_bytes())
    save(pilot / "exclude.json", {k: blocked[k] for k in roles})
    target.update(protocol=6, dev_arms=source["dev_arms"], blind_arms=source["blind_arms"],
                  compare_proposal=source.get("compare_proposal", False),
                  base_hash=identity(files_at(pilot / "bases")),
                  lineage={**record, "training_start": RANGES["smoke"][0] + 5,
                           "records": {k: record["records"][k] for k in roles},
                           "exclusions": digest(pilot / "exclude.json")})
    check(protocol_valid(target), "pilot protocol")
    save(pilot / "protocol.json", target)
    atomic(pilot / "protocol.sha256", (digest(pilot / "protocol.json") + "\n").encode())
    return target
