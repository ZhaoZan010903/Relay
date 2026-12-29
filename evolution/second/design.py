"""Sealed splits, common-random-number designs and typed SimC requests.

All generated artifacts are local. The optimizer sees only training profiles. The
development matrix is unpacked once the candidate archive is locked and the test
matrix only after the single submitted actor for every specialization is locked.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import hashlib, os, random, shutil, zipfile
import numpy as np
from .bridge.engine import Task
from evolution.arena.engine import atomic, check, digest, read, save, encode

TARGETS = (1, 2, 3, 5, 8)
DURATIONS = (90, 180, 300)
RANGES = {
    "train": (34_000_000_000, 59_000_000_000),
    "dev": (62_000_000_000, 67_000_000_000),
    "test": (110_000_000_000, 130_000_000_000),
    "smoke": (30_100_000_000, 31_000_000_000),
}
ARMS = ("native", "v1", "v2", "no_history", "no_config", "no_mechanics")
DEV_ARMS = ("native", "v1", "leader", "bc", "s1", "damped")
THIRD = "per-spec-mlp-v3-targets"
BUDGET = 8 * 3600
# Fractions of measured training simulation CPU, never of blind samples.
FOCUS = {
    "rogue_assassination": 15,
    "death_knight_frost": 15,
    "shaman_enhancement": 15,
    "warlock_affliction": 9,
    "druid_feral": 7,
    "demon_hunter_devourer": 6,
    "evoker_devastation": 5,
    "priest_shadow": 4,
    "druid_balance": 4,
}
LEADS = tuple(k for k, pct in FOCUS.items() if pct == 15)
CRITERIA = dict(
    min_gain=0.005, alpha=0.05, minimum_per_batch=200, batches=3, power=0.90, dev_sd_multiplier=1.10
)


def third(plan):
    return plan.get("architecture") == THIRD


def extra_characters(key):
    return 128 if key in LEADS else 32 if key in FOCUS else 0


def protocol_valid(plan):
    """The previous and current binary/observation contracts are separate."""
    parent = "lineage" in plan
    joint = third(plan)
    return (
        plan["architecture"] in ("per-spec-mlp-v2", THIRD)
        and plan["protocol"] == (5 if joint else 3) + int(parent)
        and plan["gate"] == CRITERIA
        and tuple(plan["dev_arms"]) == DEV_ARMS + (("previous",) if parent else ())
        and tuple(plan["blind_arms"]) == ARMS + (("no_targets",) if joint else ())
        + (("previous",) if parent and joint else ())
        + (("proposal",) if plan.get("compare_proposal") else ())
        and (not plan.get("compare_proposal") or (parent and joint))
        and (not joint or (plan["budget_s"] == BUDGET and plan["training_cpu"] == FOCUS))
    )


def identity(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def focus_seed(key, *values):
    return int(identity([key, *values])[:12], 16)


def files_at(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def link(source, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        check(digest(source) == digest(dest), "immutable file collision")
        return
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def safe_name(leaf):
    check(
        leaf
        and all(c.isascii() and (c.isalnum() or c in "_-.") for c in leaf)
        and leaf not in (".", ".."),
        "unsafe key",
    )
    return leaf


@dataclass(frozen=True)
class Scene:
    spec: str
    cid: str
    n: int
    seconds: int
    waves: tuple = ()
    lust: int = -1
    lag: int = 50
    takeover: int = 0
    potion: bool | None = None

    def __post_init__(self):
        check(self.n in TARGETS and 60 <= self.seconds <= 360, "encounter")
        check(-1 <= self.lust < self.seconds and 0 <= self.lag <= 1000, "external conditions")
        check(
            0 <= self.takeover <= self.seconds - 12
            and (self.potion is None or type(self.potion) == bool),
            "start",
        )
        end = 0
        for t, d, count in self.waves:
            check(
                t >= end and t > 0 and d > 0 and t + d < self.seconds and 1 <= count <= 8 - self.n,
                "invalid separated pack",
            )
            end = t + d

    @property
    def uid(self):
        return identity(asdict(self))[:14]

    @property
    def peak(self):
        return self.n + max((w[-1] for w in self.waves), default=0)

    @classmethod
    def load(cls, row):
        return cls(**{**row, "waves": tuple(map(tuple, row.get("waves", ())))})


def encounter(spec, cid, i, seed, *, fixed=False, flow=False, continuous=False, duration=None):
    """Use naturally inherited cooldowns, resources and buffs, never write actor state."""
    rng = random.Random(focus_seed(spec, cid, i, seed))
    n = TARGETS[i % 5]
    if duration is None:
        duration = DURATIONS[(i // 5 + i % 5) % 3]
    if fixed:
        return Scene(spec, cid, n, duration)
    if continuous:
        duration = rng.randint(72, 345)
    lust = (-1, 0, int(duration * rng.uniform(0.19, 0.77)), -1)[i % 4]
    lag = (20, 50, 85, 120, 45)[(i + seed) % 5]
    waves = ()
    if flow:
        n = 1 if i % 2 else 2
        count = min(8 - n, rng.choice((1, 2, 3, 5, 6)))
        # The two windows never overlap. Their timing, size and length are
        # not sent to the policy, even for fixed-duration benchmarks.
        waves = (
            (int(duration * rng.uniform(0.09, 0.25)),
             max(6, int(duration * rng.uniform(0.09, 0.25))), count),
            (int(duration * rng.uniform(0.55, 0.70)),
             max(6, int(duration * rng.uniform(0.10, 0.26))), rng.choice((1, 2, 3, 5))),
        )
    start = int(duration * rng.choice((0.16, 0.32, 0.52, 0.75))) if rng.random() < 0.32 else 0
    return Scene(spec, cid, n, duration, waves, lust, lag, start, rng.choice((True, False, None)))


def schedule(key, items, split, seed):
    """Assign balanced interventions independently of hero, including inherited real states."""
    rows = {}
    kinds = {}
    offset = focus_seed(key, split, "schedule", seed) % 180
    for i, r in enumerate(items):
        k = r["kind"]
        j = kinds.get(k, 0)
        kinds[k] = j + 1
        if split == "train" and k in ("s1", "anchor", "pair"):
            scene = Scene(key, r["id"], 1, 180)
        elif split == "train":
            scene = encounter(key, r["id"], i + offset, seed, flow=j % 5 == 4, continuous=j % 3 == 1)
        else:
            # Each held-out group contains all five target counts plus one
            # wave fight. Alternate the hero carrying each intervention.
            band = len(kinds) - 1
            small = split == "dev" and len(items) == 12
            size = 4 if small else 6
            slot = (j + offset + band) % size
            flow = slot == size - 1
            # Previously the wave slot was an exact multiple of the
            # duration period. Rotate independently of the target count.
            duration = DURATIONS[(slot + offset + band) % 3]
            index = (slot + 2 * band + offset // 6) % size
            ratio = (0, 0.18, 0, 0, 0.70 if band % 2 else 0.39, 0)[index]
            target_idx = (slot + 2 * band + offset) % 5 if small else slot
            scene = encounter(key, r["id"], target_idx + 5 * (offset + band), seed,
                              flow=flow, duration=duration)
            lust = (-1, 0, duration // 3, -1, 0, duration // 2)[(j + 2 * band + offset) % 6]
            scene = replace(
                scene,
                seconds=duration,
                lag=(20, 50, 85, 120, 45)[(j + 3 * band + offset) % 5],
                takeover=int(duration * ratio),
                potion=(False, True, None)[(j + 2 * band) % 3],
                lust=lust,
            )
        check(r["id"] not in rows, "duplicate fixture")
        rows[r["id"]] = scene
    return rows


def check_manifest(rows, prev, train, split):
    """Recompute signatures of effective talents and equipment, not filenames."""
    pairs = set()
    for r in rows:
        talent, gear = r["talent_sha256"], r["gear_sha256"]
        check(
            identity(r["ranks"]) == talent
            and identity([r["items"], r["gear"], r["sets"], r["effects"]]) == gear,
            "invalid effective signature",
        )
        pair = (talent, gear)
        check(pair not in pairs and pair not in prev, "repeated role configuration")
        pairs.add(pair)
        if split == "train":
            continue
        for i, novel in enumerate((("talent", "joint"), ("gear", "joint", "low"))):
            key = pair[i]
            if r["kind"] in novel:
                check(all(p[i] != key for p in prev), "unseen component leaked")
            else:
                check(any(p[i] == key for p in train), "control outside train")
    return pairs


def _pack(split, src, dst, items, keys, source_split):
    """Explicit whitelist avoids accidentally packaging credentials or old holdouts."""
    path = src / source_split
    dest = dst / split
    dest.mkdir(exist_ok=False, parents=True)
    specs = {}
    for k in keys:
        records = items["specs"][k]
        folder = dest / k
        folder.mkdir()
        for r in records:
            safe_name(r["id"])
            file = Path(r["profile"])
            check(file.parent.as_posix() == k and file.suffix == ".simc", "invalid profile path")
            safe_name(file.name)
            check(digest(path / file) == r["profile_sha256"], "changed source gear")
            shutil.copyfile(path / file, dest / file)
            vec = np.array(r["static"], dtype="<f4")
            check(np.isfinite(vec).all() and vec.shape == (items["width"],), "static config")
            atomic(folder / (r["id"] + ".f32"), vec.tobytes())
        for ally in sorted((path / k).glob("MID2_*.simc")):
            if k == "evoker_augmentation":
                shutil.copyfile(ally, folder / ally.name)
        specs[k] = records
    save(dest / "manifest.json", {"width": items["width"], "specs": specs})
    if split == "train":
        return
    with zipfile.ZipFile(dst / (split + ".zip"), "x", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.rglob("*")):
            if f.is_file():
                z.writestr(
                    zipfile.ZipInfo(f.relative_to(dest).as_posix()),
                    f.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
    shutil.rmtree(dest)


def prepare(src, legacy, engines, dest, *, minimum=300, nonce=483725, subset=None, joint=True):
    check(not dest.exists(), "use a fresh package directory")
    dest.mkdir(parents=True)
    roles = read(legacy / "roster.json")["specs"]
    ids = sorted(subset or roles.keys())
    check(subset or len(ids) == 27, "DPS inventory")
    check(0 < nonce < 1_000_000, "campaign nonce")
    schema = read(src / "schema.json")
    width = schema["width"]
    shutil.copyfile(src / "schema.json", dest / "static.json")
    plan = dict(
        protocol=5 if joint else 3,
        game="12.1.7.71586",
        commit="852a466",
        minimum=minimum,
        nonce=nonce,
        features=width,
        gate=CRITERIA,
        dry=bool(subset),
        specs={},
        engines={},
        splits={},
        scenarios={},
        seed_ranges=RANGES,
    )
    for k in ids:
        history = roles[k]
        folder = dest / "bases" / k
        folder.mkdir(parents=True)
        group = history["group"]
        if group not in plan["engines"]:
            plan["engines"][group] = digest(engines / ("simc-" + group))
        shutil.copyfile(legacy / k / "schema.json", folder / "schema.json")
        w = history.get("initial")
        if w:
            check(
                history["base_level"] >= minimum and digest(legacy / k / "initial.rly") == w["sha256"],
                "starting actor",
            )
            shutil.copyfile(legacy / k / "initial.rly", folder / "v1.rly")
        plan["specs"][k] = dict(
            group=group,
            metric=history["metric"],
            initial=w,
            heroes=[z["name"] for z in history["heroes"]],
            version=history["schema_id"],
        )
    seen = {k: set() for k in ids}
    effective = {k: set() for k in ids}
    bank = {}
    audit = read(src / "audit.json")
    check(minimum == audit["minimum"], "regenerate the sampling pack with the requested minimum")
    plan["sampling"] = dict(
        roles=digest(src / "roster.json"),
        audit=digest(src / "audit.json"),
        school="dry_train_only" if subset else "sealed",
    )
    plan["architecture"] = THIRD if joint else "per-spec-mlp-v2"
    plan["blind_arms"] = ARMS + (("no_targets",) if joint else ())
    if joint:
        plan.update(budget_s=BUDGET, training_cpu=FOCUS)
    plan["dev_arms"] = DEV_ARMS
    for split in ("train", "dev", "test"):
        source = "train" if subset else split
        manifest = src / source / "manifest.json"
        check(digest(manifest) == audit["manifests"][source], "unexpected manifest")
        m = read(manifest)
        if subset:
            # No rehearsal can open a real development or blind profile.
            # The smoke fixtures are disjoint slices of TRAIN, with smoke seeds.
            a, b = {"train": (0, 36), "dev": (36, 42), "test": (42, 48)}[split]
            for name in ids:
                m["specs"][name] = m["specs"][name][a:b]
                if split != "train":
                    for r in m["specs"][name]:
                        r["kind"] = "smoke"
        check(width == m["width"] and all(k in m["specs"] for k in ids), "config width or key")
        proto = {}
        for k in ids:
            rows = m["specs"][k]
            for r in rows:
                if r["ilvl"] < minimum:
                    check(split == "test" and r["kind"] == "low", "low configuration leaked")
                if r["kind"] == "low":
                    check(r["ilvl"] < minimum, "incorrect low bin")
            pairs = check_manifest(rows, effective[k], bank.get(k), split if not subset else "train")
            if split == "train":
                bank[k] = pairs
            effective[k] |= pairs
            hashes = set(r["profile_sha256"] for r in rows)
            check(not (seen[k] & hashes), "identical files across splits")
            seen[k] |= hashes
            scen = schedule(k, rows, split, nonce)
            proto[k] = [dict(scene=asdict(scen[r["id"]]), kind=r["kind"], hero=r["hero"]) for r in rows]
        plan["scenarios"][split] = proto
        _pack(split, src, dest, m, ids, source)
        plan["splits"][split] = (
            identity(files_at(dest / split)) if split == "train" else digest(dest / (split + ".zip"))
        )
    plan["train_size"] = {k: len(rows) for k, rows in plan["scenarios"]["train"].items()}
    plan["base_hash"] = identity(files_at(dest / "bases"))
    plan["static_hash"] = digest(dest / "static.json")
    save(dest / "protocol.json", plan)
    atomic(dest / "protocol.sha256", (digest(dest / "protocol.json") + "\n").encode())
    return plan


class Inputs:
    def __init__(self, root, out, bin_dir):
        self.root = Path(root).resolve()
        self.out = Path(out).resolve()
        self.engines = Path(bin_dir).resolve()
        self.plan = plan = read(self.root / "protocol.json")
        self.fingerprint = digest(self.root / "protocol.json")
        check(
            self.fingerprint == (self.root / "protocol.sha256").read_text().strip()
            and protocol_valid(plan),
            "locked design changed",
        )
        self.keys = sorted(plan["specs"])
        self.dry = plan["dry"]
        self.meta = plan["specs"]
        self.schemas = {k: read(self.root / "bases" / k / "schema.json") for k in self.keys}
        check(
            identity(files_at(self.root / "bases")) == plan["base_hash"]
            and digest(self.root / "static.json") == plan["static_hash"],
            "changed input",
        )
        for group, h in plan["engines"].items():
            check(digest(self.engines / ("simc-" + group)) == h, "executable changed")
        check(identity(files_at(self.root / "train")) == plan["splits"]["train"], "training set changed")
        self.phase = "train"
        self.folders = {"train": self.root / "train"}
        if "lineage" in plan:
            check(
                digest(self.root / "exclude.json") == plan["lineage"]["exclusions"],
                "changed cross-campaign exclusions",
            )
        self.rows = {}
        self.scenes = {}
        self._index("train")

    def _index(self, split):
        data = read(self.folders[split] / "manifest.json")
        self.rows[split] = {}
        self.scenes[split] = {}
        for k in self.keys:
            items = data["specs"][k]
            self.rows[split][k] = {r["id"]: r for r in items}
            self.scenes[split][k] = {
                r["scene"]["cid"]: Scene.load(r["scene"]) for r in self.plan["scenarios"][split][k]
            }
            check(set(self.rows[split][k]) == set(self.scenes[split][k]), "manifest scene mismatch")
            for r in items:
                if split != "test":
                    check(r["ilvl"] >= self.plan["minimum"], "low level leak")
                if k == "evoker_augmentation":
                    for ally in self.schemas[k]["roster"][1:]:
                        check(
                            digest(self.folders[split] / k / ally["profile"]) == ally["sha256"],
                            "team member changed",
                        )

    def unlock(self, split, receipt):
        check((self.phase, split) in (("train", "dev"), ("dev", "test")), "split order")
        file = self.out / (split + ".lock.json")
        lock = read(file)
        check(
            receipt == digest(file)
            and lock["protocol"] == self.fingerprint
            and set(lock["models"]) == set(self.keys),
            "freeze receipt",
        )
        for k, weights in lock["models"].items():
            for name, h in weights.items():
                check(
                    digest(self.out / "models" / k / safe_name(name)) == h, "weight changed after freeze"
                )
        archive = self.root / (split + ".zip")
        check(digest(archive) == self.plan["splits"][split], "changed sealed split")
        self.folders[split] = dst = self.out / "inputs" / split
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                path = Path(name)
                check(
                    not path.is_absolute() and len(path.parts) <= 2 and ".." not in path.parts,
                    "bad archive",
                )
                atomic(dst / path, z.read(name))
        self.phase = split
        self._index(split)

    def row(self, s):
        return self.rows[self.phase][s.spec][s.cid]

    def job(
        self, s, base, count, arm="native", record="summary", *, temperature=0.0, head=None, queries=8
    ):
        """Keep one identical physical context for all methods. No evaluation traces."""
        row = self.row(s)
        split = self.phase
        low, hi = RANGES["smoke" if self.dry else split]
        check(
            low <= base
            and base + (2 if s.takeover else 1) * count < hi
            and (split == "train" or record == "summary"),
            "split seed/trace policy",
        )
        check(
            split == "train"
            or (self.scenes[split][s.spec][s.cid] == s and temperature == 0 and head is None),
            "changed experiment",
        )
        check(record in ("summary", "learn", "full_learn", "dagger"), "unsupported trace mode")
        if split != "train":
            check(arm not in ("teacher", "candidate"), "training role outside training")
            check(
                arm in (self.plan["dev_arms"] if split == "dev" else self.plan["blind_arms"]),
                "unregistered experiment arm",
            )
        folder = self.folders[split]
        model = self.out / "models" / s.spec
        mode = "off" if arm == "native" else "teacher" if arm == "teacher" else "pure"
        actor = model / "v1.rly" if mode == "pure" else None
        if mode == "pure" and arm != "v1" and head is None:
            head = model / (safe_name(arm) + ".head")
        static = folder / s.spec / (s.cid + ".f32") if head else None
        check(mode == "pure" or not temperature, "teacher exploration")
        return Task(
            group=self.meta[s.spec]["group"],
            profile=folder / row["profile"],
            targets=s.n,
            seconds=s.seconds,
            base=base,
            count=count,
            actor=actor,
            record=record,
            mode=mode,
            temperature=temperature,
            width=len(self.schemas[s.spec]["features"]),
            head=head,
            waves=s.waves,
            lust=s.lust,
            lag_ms=s.lag,
            queries=queries,
            static=static,
            memory=arm != "no_history",
            takeover=0 if mode == "teacher" else s.takeover,
            potion=s.potion,
            natural=True,
        )
