"""Bounded IPC to independent, one-thread-per-combat SimC children, Linux only."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import select
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

TARGETS = (1, 2, 3, 5, 8)
DURATIONS = range(60, 361)
DEST = Path(__file__).resolve().parents[3] / "build/third-bridge"
Z_WIDTH = 256
M_WIDTH = 128
MECHANISM = np.dtype([("id", "<i4"), ("counters", "<f8", (64,))])
TRACE = ("learn", "full_learn", "dagger")
TRAIN_LO, TRAIN_HI = 34_000_000_000, 59_000_000_000
SMOKE_LO, SMOKE_HI = 30_100_000_000, 31_000_000_000
METRICS = np.dtype(
    [("id", "<i4"), ("inference_ns", "<u8")]
    + [(k, "<i4") for k in ("inference_count", "queries", "labels", "waits", "actions", "forced")]
    + [(k, "<f8", (3,)) for k in ("opening", "gained", "spent", "overflow")]
    + [
        ("wave_time", "<f8"),
        ("wave_resources", "<f8", (3,)),
        ("wave_buffs", "<i4"),
        ("wave_cds", "<i4"),
        ("wave_damage", "<f8"),
        ("takeover_time", "<f8"),
        ("prefix_damage", "<f8"),
        ("prefix_calls", "<i4"),
        ("prefix_potion_used", "<i4"),
        ("potion_used", "<i4"),
    ]
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name("." + path.name + ".partial")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save(path, obj):
    atomic(path, encode(obj) + b"\n")


def cpu_capacity():
    limits = [len(os.sched_getaffinity(0))]
    p = Path("/sys/fs/cgroup/cpu.max")
    if p.exists():
        allowance, period = p.read_text().strip().split()
        if allowance != "max":
            limits.append(max(1, math.ceil(int(allowance) / int(period))))
    p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if p.exists() and int(p.read_text()) > 0:
        limits.append(
            max(1, math.ceil(int(p.read_text()) / int(p.with_name("cpu.cfs_period_us").read_text())))
        )
    return min(limits)


@dataclass(frozen=True)
class Task:
    group: str
    profile: Path
    targets: int
    seconds: int
    base: int
    count: int
    actor: Path | None = None
    record: str = "summary"
    mode: str = "pure"
    temperature: float = 0.0
    width: int = 0
    head: Path | None = None
    waves: tuple[tuple[int, int, int], ...] = ()
    lust: int | None = None
    lag_ms: int | None = None
    queries: int = 8
    static: Path | None = None
    memory: bool = True
    missing: float = 0.0
    delay_ms: int = 0
    noise: float = 0.0
    natural: bool = False
    extended: bool = True
    takeover: float = 0.0
    potion: bool | None = None

    @property
    def stride(self):
        return 2 if self.takeover else 1

    @property
    def last_seed(self):
        return self.base + self.stride * (self.count - 1) + 1


@dataclass
class Result:
    score: np.ndarray
    cpu: float
    time: float
    steps: np.ndarray | None = None
    report: dict | None = None
    decisions: int = 0
    controls: int = 0
    metrics: np.ndarray | None = None
    mechanism: np.ndarray | None = None


def legacy_dtype(width):
    return np.dtype(
        [
            ("id", "<i4"),
            ("mask", "<u8"),
            ("a", "<i4"),
            ("b", "<i4"),
            ("lp", "<f4"),
            ("q", "<f8"),
            ("x", "<f4", (width,)),
            ("z", "<f4", (Z_WIDTH,)),
            ("prior", "<f4", (64,)),
            ("target", "<f4", (64,)),
            ("hist", "<f4", (12, 8)),
            ("label", "<i4"),
            ("value", "<f4"),
        ]
    )


def dtype(width):
    return np.dtype(
        legacy_dtype(width).descr
        + [
            ("m", "<f4", (M_WIDTH,)),
            ("target_mask", "u1", (64,)),
            ("cast", "<i4"),
            ("label_cast", "<i4"),
            ("current", "<i4"),
            ("target_scores", "<f4", (8,)),
            ("entity", "<i4", (8,)),
        ]
    )


def validate_targets(s, teacher=False):
    """Validate both conditional choices using only the pre-decision mask."""
    rows = np.arange(len(s))
    entity = s["entity"]
    alive = entity >= 0
    current = s["current"]
    tm = s["target_mask"]
    occupied = np.packbits(alive, axis=1, bitorder="little")
    legal = np.unpackbits(s["mask"].copy().view("u1").reshape(-1, 8), axis=1, bitorder="little")
    check(
        np.all((s["m"] >= 0) & (s["m"] <= 1))
        and np.isfinite(s["target_scores"]).all()
        and np.all(entity >= -1)
        and np.all((current >= -1) & (current < 8))
        and np.all((current == -1) | alive[rows, current])
        and not np.any(tm & ~occupied)
        and not np.any(tm[:, 0])
        and not np.any(tm[legal == 0]),
        "invalid entity or target mask",
    )
    ordered = np.sort(entity, axis=1)
    check(
        not np.any((ordered[:, :-1] >= 0) & (ordered[:, :-1] == ordered[:, 1:])),
        "duplicate enemy",
    )
    for action, cast in (("a", "cast"), ("label", "label_cast")):
        a, t = s[action], s[cast]
        check(np.all((a >= (-1 if action == "label" else 0)) & (a < 64)), "invalid action ID")
        bits = np.where(a == -1, 0, tm[rows, a])
        check(
            np.all((t >= -1) & (t < 8))
            and np.all((t == -1) == (bits == 0))
            and np.all((t == -1) | ((bits >> np.maximum(t, 0)) & 1)),
            "illegal " + cast,
        )
    allowed = np.unpackbits(tm[rows, s["a"], None], axis=1, bitorder="little")
    check(not np.any(s["target_scores"][allowed == 0]), "nonzero scores outside legal slots")
    if teacher:
        check(
            np.array_equal(s["a"], s["label"]) and np.array_equal(s["cast"], s["label_cast"]),
            "teacher changed the target",
        )


def parse(folder, t, cpu, lag):
    pairs = np.fromstring((folder / "paired.tsv").read_text(), sep=" ", dtype=np.float64)
    check(pairs.size == 5 * t.count, "pair count")
    pairs = pairs.reshape(-1, 5)
    check(
        np.isfinite(pairs).all()
        and np.array_equal(pairs[:, 0], np.arange(1, t.count + 1))
        and np.array_equal(pairs[:, 1], pairs[:, 0] + t.base)
        and np.max(abs(pairs[:, 2] - t.seconds)) <= 0.01
        and np.min(pairs[:, 4]) >= 0
        and np.max(abs(pairs[:, 4] - pairs[:, 3] / pairs[:, 2])) < 1e-6,
        "iteration, seed, time or damage mismatch",
    )
    result = Result(pairs[:, 4].copy(), cpu, lag)
    if t.mode != "off" or t.takeover > 0:
        rows = (folder / "summary.tsv").read_bytes().splitlines()
        check(len(rows) == t.count + 1, "missing summary")
        header = rows[0].split(b"\t")
        check(
            header[:6] == b"iteration seed duration damage dps decisions".split()
            and header[8:10] == [b"delegated", b"fallback"]
            and header[13] == b"mode",
            "summary schema",
        )
        label = b"observe" if t.mode == "off" else t.mode.encode()
        for i, line in enumerate(rows[1:], 1):
            r = line.split(b"\t", 14)
            check(
                r[8] == r[9] == b"0"
                and r[13] == label
                and int(r[0]) == i
                and int(r[1]) == t.base + i
                and abs(float(r[4]) - result.score[i - 1]) < 1e-5
                and abs(float(r[2]) - pairs[i - 1, 2]) < 1e-5,
                "fallback, delegation, seed or team score mismatch",
            )
            if t.mode == "pure":
                check(int(r[5]) > 0, "no actor decisions")
            result.decisions += int(r[5])
        m = np.fromfile(folder / "metrics.bin", dtype=METRICS)
        check(
            len(m) == t.count
            and np.array_equal(m["id"], pairs[:, 0])
            and np.all((m["queries"] <= t.queries) & (m["labels"] <= m["queries"]))
            and np.sum(m["waits"] + m["actions"]) == result.decisions
            and all(np.isfinite(m[k]).all() for k in METRICS.names),
            "metrics mismatch",
        )
        if t.takeover:
            check(np.all((m["takeover_time"] >= t.takeover) & (m["prefix_calls"] > 0)), "missing prefix")
        if t.potion is False:
            check(
                not m["potion_used"].any() and not m["prefix_potion_used"].any(),
                "potion suppression failed",
            )
        result.metrics = m
        extra = folder / "mechanism.bin"
        if extra.exists():
            observations = np.fromfile(extra, dtype=MECHANISM)
            check(
                extra.stat().st_size == MECHANISM.itemsize * t.count
                and np.array_equal(observations["id"], m["id"])
                and np.isfinite(observations["counters"]).all(),
                "mechanism diagnostics mismatch",
            )
            result.mechanism = observations
    if t.record in TRACE:
        file = folder / "steps.bin"
        dt = dtype(t.width) if result.mechanism is not None else legacy_dtype(t.width)
        check(t.width > 0 and file.stat().st_size % dt.itemsize == 0, "broken trace")
        s = np.fromfile(file, dtype=dt)
        check(
            np.all((s["id"] > 0) & (s["id"] <= t.count))
            and all(
                np.isfinite(s[k]).all()
                for k in ("lp", "q", "x", "z", "prior", "target", "hist", "value")
            )
            and np.all((s["label"] == -1) | ((s["mask"] >> s["label"].astype("u8")) & 1))
            and all(np.all((s["mask"] >> s[k].astype("u8")) & 1) for k in ("a", "b")),
            "nonlegal action or trace",
        )
        if result.mechanism is not None:
            validate_targets(s, t.mode == "teacher")
        expected = m["waits"] + m["actions"]
        if t.record != "full_learn":
            expected -= m["forced"]
        check(np.array_equal(np.bincount(s["id"], minlength=t.count + 1)[1:], expected), "missing steps")
        if t.record == "dagger":
            check(
                np.array_equal(
                    np.bincount(s["id"][s["label"] >= 0], minlength=t.count + 1)[1:], m["labels"]
                ),
                "missing labels",
            )
        check(np.all(s["x"][:, 2] == 0) and np.all(s["x"][:, 1] % 5 == 0), "unfiltered horizon")
        if t.takeover:
            check(np.all(s["x"][:, 0] >= t.takeover - 1e-4), "pre-takeover decision")
        result.steps = s
    return result


class Worker:
    def __init__(self, exe, workspace):
        self.workspace = workspace
        self.p = subprocess.Popen(
            [str(exe.resolve())],
            cwd=workspace,
            env={
                "PATH": os.defpath,
                "LANG": "C",
                "LC_ALL": "C",
                "HOME": str(workspace),
                "RELAY_BATCH_STDIN": "1",
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        try:
            check(self.line(80) == b"READY", "failed worker init")
        except BaseException:
            self.close()
            raise

    def line(self, timeout):
        if not select.select([self.p.stdout], [], [], timeout)[0]:
            raise TimeoutError("SimC child timeout")
        return self.p.stdout.readline().strip()

    def run(self, t):
        check(
            t.group in ("core", "extra", "team", "sub")
            and all(isinstance(k, (int, np.integer)) for k in (t.targets, t.seconds, t.count, t.base))
            and t.targets in TARGETS
            and t.seconds in DURATIONS
            and 0 < t.count <= 4096
            and 4000000 <= t.base
            and t.last_seed < (1 << 44)
            and math.isfinite(t.temperature)
            and t.temperature >= 0
            and (t.mode == "pure" or not t.temperature)
            and all(f is None or f.is_file() for f in (t.profile, t.actor, t.static, t.head))
            and ((t.actor is not None) == (t.mode == "pure"))
            and t.record in ("summary", *TRACE)
            and (not t.head or (t.mode == "pure" and t.static))
            and (t.mode == "pure" or t.record != "dagger")
            and (t.mode != "off" or t.record not in TRACE)
            and (t.record not in TRACE or 0 < t.width <= 512)
            and 0 <= t.takeover < t.seconds
            and (t.mode != "teacher" or not t.takeover)
            and (t.potion is None or isinstance(t.potion, bool))
            and not (t.noise or t.delay_ms or t.missing)
            and 6 <= t.queries <= 12
            and (t.lust is None or -1 <= t.lust < t.seconds)
            and (t.lag_ms is None or 0 <= t.lag_ms <= 1000)
            and t.mode in ("pure", "teacher", "off")
            and (
                t.record == "summary"
                or (TRAIN_LO <= t.base and t.last_seed < TRAIN_HI)
                or (SMOKE_LO <= t.base and t.last_seed < SMOKE_HI)
            ),
            "invalid worker request",
        )
        check(t.profile.parent.name != "evoker_augmentation" or t.group == "team", "wrong team")
        if t.takeover and t.count > 1:
            # Keep native warm-up independent of the previous model-controlled suffix.
            parts = [self.run(replace(t, count=1, base=t.base + t.stride * i)) for i in range(t.count)]
            for i, r in enumerate(parts, 1):
                r.metrics["id"] = i
                if r.mechanism is not None:
                    r.mechanism["id"] = i
                if r.steps is not None:
                    r.steps["id"] = i
            return Result(
                score=np.concatenate([r.score for r in parts]),
                cpu=sum(r.cpu for r in parts),
                time=sum(r.time for r in parts),
                decisions=sum(r.decisions for r in parts),
                metrics=np.concatenate([r.metrics for r in parts]),
                mechanism=(
                    None if parts[0].mechanism is None else np.concatenate([r.mechanism for r in parts])
                ),
                steps=None if parts[0].steps is None else np.concatenate([r.steps for r in parts]),
            )
        stop = 0
        for first, duration, n in t.waves:
            check(
                first >= stop
                and duration > 0
                and first + duration <= t.seconds
                and 1 <= n <= 8 - t.targets,
                "invalid wave",
            )
            stop = first + duration
        with tempfile.TemporaryDirectory(dir=self.workspace) as parent:
            out = Path(parent) / "r"
            fields = [
                out,
                t.profile.resolve(),
                t.mode,
                t.actor.resolve() if t.actor else "-",
                t.targets,
                t.seconds,
                t.count,
                t.base,
                "-",
                t.temperature,
                t.base ^ 0x63EA9,
                t.record,
                t.head.resolve() if t.head else "-",
                t.static.resolve() if t.static else "-",
                t.queries,
                int(t.memory),
                t.missing,
                t.delay_ms,
                t.noise,
                t.lust if t.lust is not None else -2,
                t.lag_ms if t.lag_ms is not None else -1,
                int(t.natural),
                int(t.group == "team"),
                int(t.extended),
                t.takeover,
                -1 if t.potion is None else int(t.potion),
                *(v for wave in t.waves for v in wave),
            ]
            check(all(not set(str(v)) & set("\t\r\n") for v in fields), "invalid path")
            start = time.monotonic()
            self.p.stdin.write(("\t".join(map(str, fields)) + "\n").encode())
            status = self.line(max(100, t.count * 5)).split(b"\t")
            if len(status) != 4 or status[0] != b"0":
                err = out / "stderr.log"
                raise RuntimeError(
                    f"{t.profile.parent.name}/{t.profile.name} {t.mode} {status[:1]} "
                    + (err.read_text(errors="replace")[-420:] if err.exists() else "worker stopped")
                )
            return parse(out, t, (int(status[1]) + int(status[2])) * 1e-6, time.monotonic() - start)

    def close(self):
        with suppress(Exception):
            self.p.stdin.close()
        try:
            self.p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()


class Pool:
    """Independent supervisors per active CPU and engine. Only DBC pages are shared."""

    def __init__(self, engines, workers, workspace=None):
        self.engines = Path(engines)
        self.workers = workers
        self.local = threading.local()
        self.pool = []
        self.lock = threading.Lock()
        check(0 < workers <= 192, "worker limit")
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.workdir = tempfile.TemporaryDirectory(dir=workspace)
        self.workspace = Path(self.workdir.name).resolve()
        self.stats = collections.Counter()

    def call(self, t):
        if not hasattr(self.local, "engines"):
            self.local.engines = {}
        cache = self.local.engines
        if t.group not in cache:
            worker = Worker(self.engines / ("simc-" + t.group), self.workspace)
            cache[t.group] = worker
            with self.lock:
                self.pool.append(worker)
        try:
            return cache[t.group].run(t)
        except BaseException:
            cache.pop(t.group).close()
            raise

    def run(self, tasks):
        jobs = [self.executor.submit(self.call, t) for t in tasks]
        out = [j.result() for j in jobs]
        for t, r in zip(tasks, out):
            self.stats["batches"] += 1
            self.stats["cpu"] += r.cpu
            self.stats["decisions"] += r.decisions
            self.stats["shams"] += r.controls
            self.stats[t.mode + "_fights"] += t.count
            if r.steps is not None:
                self.stats[t.record + "_states"] += len(r.steps)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown(wait=True, cancel_futures=True)
        for w in self.pool:
            w.close()
        self.workdir.cleanup()
