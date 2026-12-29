"""Bounded IPC to independent, one-thread-per-combat SimC children, Linux only."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import collections, hashlib, json, math, os, select, subprocess, tempfile, threading, time
import numpy as np

TARGETS = (1, 2, 3, 5, 8)
DURATIONS = (90, 180, 300)
TRAIN_LO, TRAIN_HI = 30_000_000_000, 60_000_000_000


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


@dataclass
class Result:
    score: np.ndarray
    cpu: float
    time: float
    steps: np.ndarray | None = None
    report: dict | None = None
    decisions: int = 0
    controls: int = 0


def dtype(width):
    return np.dtype(
        [
            ("id", "<i4"),
            ("mask", "<u8"),
            ("a", "<i4"),
            ("b", "<i4"),
            ("lp", "<f4"),
            ("q", "<f8"),
            ("x", "<f4", (width,)),
        ]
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
    if t.mode != "off":
        rows = (folder / "summary.tsv").read_bytes().splitlines()
        check(len(rows) == t.count + 1, "missing summary")
        header = rows[0].split(b"\t")
        check(
            header[:6] == b"iteration seed duration damage dps decisions".split()
            and header[8:10] == [b"delegated", b"fallback"]
            and header[13] == b"mode",
            "summary schema",
        )
        label = t.mode.encode()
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
    if t.record in ("cf", "learn"):
        file = folder / "steps.bin"
        dt = dtype(t.width)
        check(t.width > 0 and file.stat().st_size % dt.itemsize == 0, "broken trace")
        s = np.fromfile(file, dtype=dt)
        check(
            np.all((s["id"] > 0) & (s["id"] <= t.count))
            and all(np.isfinite(s[k]).all() for k in ("lp", "q", "x"))
            and all(np.all((s["mask"] >> s[k].astype("u8")) & 1) for k in ("a", "b")),
            "nonlegal action or trace",
        )
        if t.record == "cf":
            ctl = s[::2]
            alt = s[1::2]
            check(
                len(ctl) == len(alt)
                and np.array_equal(ctl["b"], ctl["a"])
                and np.all(alt["b"] != alt["a"])
                and all(np.array_equal(ctl[k], alt[k]) for k in ("id", "x", "mask", "a"))
                and np.allclose(ctl["q"], result.score[ctl["id"] - 1], rtol=1e-10, atol=1e-6),
                "sham replay diverged",
            )
            result.controls = len(ctl)
            s = alt.copy()
        result.steps = s
    if t.record == "full":
        result.report = read(folder / "run.json")["sim"]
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
            t.targets in TARGETS
            and t.seconds in DURATIONS
            and 0 < t.count <= 4096
            and ((t.actor is not None) == (t.mode == "pure"))
            and t.record in ("summary", "full", "learn", "cf")
            and t.mode in ("pure", "teacher", "off")
            and (t.record not in ("cf", "learn") or (TRAIN_LO <= t.base and t.base + t.count < TRAIN_HI)),
            "invalid worker request",
        )
        check(t.profile.parent.name != "evoker_augmentation" or t.group == "team", "wrong team")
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
