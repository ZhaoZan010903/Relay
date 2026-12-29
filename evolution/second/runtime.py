"""Resource accounting, persistent stages and bounded retries. One foreground experiment only."""

from __future__ import annotations
import collections, hashlib, io, platform, resource, shutil, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .bridge.engine import Pool, cpu_capacity
from .design import atomic, save, read, encode, digest, identity, RANGES, check


def clock():
    return time.monotonic()


def compact_npz(path, **data):
    stream = io.BytesIO()
    np.savez_compressed(stream, **data)
    atomic(path, stream.getvalue())


def memory_gib():
    limit = int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1]) * 1024
    for fn in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        path = Path(fn)
        if path.is_file() and path.read_text().strip().isdigit():
            limit = min(limit, int(path.read_text()))
    return limit / 2**30


def capacity(requested):
    return max(1, min(max(1, int(memory_gib() - 3)), cpu_capacity(), requested or 128))


def usage():
    use = [resource.getrusage(k) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(u.ru_utime + u.ru_stime for u in use)


def gpu_status():
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            timeout=5,
            text=True,
        )
        names = ("gpu_pct", "vram_mib", "total_mib", "watts")
        parts = r.stdout.strip().splitlines()[0].split(",")
        return {
            name: float(x) for name, x in zip(names, parts) if x.strip().replace(".", "", 1).isdigit()
        }
    except (subprocess.TimeoutExpired, OSError, IndexError, ValueError):
        return {}


def process_ticks():
    # In Colab the visible cgroup may miss all forked workers. Running
    # processes plus their waited children avoid a control-process-only trace.
    import os
    from .ops.sync_node import tree_meter

    try:
        value = tree_meter(os.getpid())
        return value["cpu_seconds"] if value["processes"] else None
    except (OSError, ValueError, IndexError):
        return None


class Monitor:
    def __init__(self, run):
        self.run = run
        self.end = threading.Event()
        self.thread = threading.Thread(target=self.record, daemon=True, name="resource-meter")

    def record(self):
        previous = None
        with (self.run.out / "resources.jsonl").open("ab") as log:
            while True:
                now = clock()
                tick = process_ticks()
                sim = self.run.counts.get("sim_cpu", 0.0)
                entry = {
                    "s": round(self.run.elapsed(), 3),
                    "phase": self.run.state["phase"],
                    "cpu_s": tick,
                    "sim_s": round(sim, 4),
                    "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "free_gib": round(shutil.disk_usage(self.run.out).free / 2**30, 2),
                }
                if previous and now > previous[0] and tick is not None and previous[1] is not None:
                    v = tick - previous[1]
                    if v >= 0:
                        entry["tree_pct"] = round(100 * v / (now - previous[0]) / self.run.workers, 3)
                previous = now, tick
                if self.run.device == "cuda":
                    entry.update(gpu_status())
                log.write(encode(entry) + b"\n")
                log.flush()
                save(self.run.out / "meter.json", entry)
                if self.end.wait(6 if not self.run.smoke else 1):
                    break

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.end.set()
        self.thread.join(7)


def source_digest():
    current = Path(__file__).parent
    names = [
        "design.py",
        "runtime.py",
        "training.py",
        "selection.py",
        "controller.py",
        "cost.py",
        "evaluation.py",
        "publish.py",
        "scores.py",
    ]
    input_files = [current / n for n in names]
    for folder in (current / "learner", current / "bridge"):
        input_files += [
            folder / n
            for n in (
                ("engine.py", "__init__.py")
                if folder.name == "bridge"
                else ("__init__.py", "model.py", "batch.py", "train.py")
            )
        ]
    extra = current.parent / "arena"
    return identity(
        {
            p.relative_to(current.parent).as_posix(): digest(p)
            for p in [*input_files, extra / "engine.py", extra / "learn.py"]
            if p.is_file()
        }
    )


def validate_log(out, state):
    prev = ""
    for i in range(state["serial"]):
        path = out / "log" / f"{i:06d}.json"
        row = read(path)
        check(row["serial"] == i and row["previous"] == prev, "broken checkpoint chain")
        prev = digest(path)
    check(prev == state["log_sha"], "checkpoint tail mismatch")
    for k, r in state["specs"].items():
        for f, sha in r["files"].items():
            check(digest(out / "models" / k / f) == sha, "model revision missing or changed")
    for k in ("dev", "test", "extra"):
        if k + "_lock" in state:
            check(digest(out / (k + ".lock.json")) == state[k + "_lock"], "sealed model set changed")


class InterruptedTest(Exception):
    pass


class Expired(Exception):
    pass


class Experiment:
    def __init__(self, inputs, out, workers, device, seconds, resume=False, stop_after=None):
        self.input = inputs
        self.out = Path(out)
        self.out.mkdir(exist_ok=True, parents=True)
        self.workers = workers
        self.device = device
        self.limit = seconds
        self.smoke = inputs.dry
        self.begin = clock()
        self.startup = time.time()
        self.stop_after = stop_after
        check(
            self.smoke
            or (
                not stop_after
                and len(inputs.keys) == 27
                and seconds == inputs.plan.get("budget_s", 7200)
                and seconds in (7200, 28800)
                and device == "cuda"
            ),
            "full campaign requires GPU, all DPS specs and bounded time",
        )
        base = self.out / "state.json"
        stamp = source_digest()
        if resume:
            s = read(base)
            check(
                (s["protocol"], s["duration"], s["source"]) == (inputs.fingerprint, seconds, stamp),
                "resume identity",
            )
            validate_log(self.out, s)
            check(s["phase"] not in ("complete", "expired", "partial"), "no active generation to resume")
            self.prior = s["elapsed"]
            if (self.out / "meter.json").is_file():
                self.prior = max(self.prior, float(read(self.out / "meter.json")["s"]))
        else:
            check(not base.exists(), "previous run present")
            initial = {
                k: dict(
                    files={},
                    champion=None,
                    history=[],
                    evidence={},
                    visits={},
                    generation=0,
                    accepted=0,
                    stale=0,
                    rate=0.18,
                    radius=0.32,
                    scout={},
                    labels=0,
                    training=0,
                )
                for k in inputs.keys
            }
            start = RANGES["smoke" if self.smoke else "train"][0] + inputs.plan["nonce"] * 110
            if "lineage" in inputs.plan:
                start = max(start, inputs.plan["lineage"]["training_start"])
            s = dict(
                protocol=inputs.fingerprint,
                duration=seconds,
                source=stamp,
                serial=0,
                log_sha="",
                elapsed=0.0,
                next_seed=start,
                phase="boot",
                started=self.startup,
                hardware=[],
                counts={},
                specs=initial,
                retries=0,
                dev_done=0,
                test_done=0,
                completed=[],
                generations=0,
                fit_calls=0,
                fit_s=0.0,
                fit_overlap=0.0,
                stages={},
                artifacts={},
            )
            self.prior = 0.0
        self.state = s
        self.counts = collections.Counter(s["counts"])
        self.error_lock = threading.Lock()
        self.lock = threading.Lock()
        self.pool = Pool(self.input.engines, workers)
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="arena")
        self.prefix_hashes = {}
        self.live = 0
        self.active_cpu = 0.0
        self.keys = inputs.keys

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.pool.__exit__(*args)

    def elapsed(self):
        return self.prior + clock() - self.begin

    def remaining(self):
        return self.limit - self.elapsed()

    def init_gpu(self):
        from evolution.arena.learn import setup
        import torch

        g = setup(self.device)
        props = {
            "accelerator": g,
            "cpu_quota": cpu_capacity(),
            "workers": self.workers,
            "runtime_gib": round(memory_gib(), 2),
            "start_s": self.prior,
            "fingerprint": self.input.fingerprint,
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "numpy": np.__version__,
        }
        if self.device == "cuda":
            vram = int(torch.cuda.get_device_properties(0).total_memory // 2**20)
            props.update(vram_mib=vram, sm=torch.cuda.get_device_capability(), cuda=torch.version.cuda)
        self.state["hardware"].append(props)
        self.batch_size = 384 if props.get("vram_mib", 0) < 20000 else (768 if vram >= 60000 else 512)
        self.batch_size = min(self.batch_size, self.state.get("batch_ceiling", 2048))
        self.memcap = min(3600, max(1200, int(memory_gib() * 110)))
        self.memcap = 210 if self.smoke else self.memcap
        if self.smoke:
            self.batch_size = 64
        print("ACCELERATOR", g, self.workers, flush=True)

    def progress(self, action="", key=""):
        s = self.state
        return dict(
            step=s["serial"],
            phase=s["phase"],
            action=action,
            spec=key,
            s=round(self.elapsed(), 1),
            budget=self.limit,
            models=sum(bool(r.get("champion")) for r in s["specs"].values()),
            trained=sum(r["generation"] > 0 for r in s["specs"].values()),
            generation=s["generations"],
            floor=min(r["generation"] for r in s["specs"].values()),
            accepted=sum(r["accepted"] for r in s["specs"].values()),
            workers=self.workers,
            retries=s["retries"],
            cpu_s=round(self.counts["sim_cpu"], 3),
            fit_s=round(s["fit_s"], 3),
            gpu=s["hardware"][-1]["accelerator"],
            episodes=self.counts["episodes"],
            queried=self.counts["queries"],
            labels=self.counts["labels"],
            fit_calls=s["fit_calls"],
            test=s["test_done"],
            test_target=s.get("test_target", 0),
            dev=s["dev_done"],
            dev_target=s.get("dev_target", 0),
            stop_fit=round(s.get("fit_until", 0), 2),
            check=s["log_sha"][:12],
        )

    def commit(self, action, **notes):
        s = self.state
        s["elapsed"] = self.elapsed()
        with self.lock:
            s["counts"] = dict(self.counts)
        file = self.out / "log" / ("%06d.json" % s["serial"])
        save(
            file,
            dict(
                action=action,
                previous=s["log_sha"],
                serial=s["serial"],
                phase=s["phase"],
                next_seed=s["next_seed"],
                elapsed=s["elapsed"],
                **notes,
            ),
        )
        s["serial"] += 1
        s["log_sha"] = digest(file)
        save(self.out / "state.json", s)
        info = self.progress(action, notes.get("key", ""))
        save(self.out / "progress.json", info)
        print("COMMITTED", s["serial"], s["phase"], action, info["s"], flush=True)
        if self.stop_after == s["serial"]:
            raise InterruptedTest("deliberate resume test")

    def advance(self, new):
        prev = self.state["phase"]
        self.state["stages"][prev] = self.elapsed()
        self.state["phase"] = new
        self.commit("phase", previous_stage=prev)

    def next(self, n):
        check(1 <= n <= 4096 and self.input.phase == "train", "no fitting after training lock")
        seed = self.state["next_seed"]
        self.state["next_seed"] += n * 2 + 1
        check(
            self.state["next_seed"] < RANGES["smoke" if self.smoke else "train"][1],
            "training seeds exhausted",
        )
        return seed

    def reserve(self, k, purpose, n):
        # Reuse reservations of prefetched jobs across an interrupted stage.
        bank = self.state["specs"][k].setdefault("reserved", {})
        if purpose not in bank:
            bank[purpose] = (self.next(n), n)
        check(bank[purpose][1] == n, "changed reservation")
        return bank[purpose][0]

    def fault(self, where, e):
        with self.error_lock:
            # No credentials, profile bodies or raw remote output are logged.
            self.state["retries"] += 1
            row = dict(
                s=round(self.elapsed(), 3),
                where=where,
                category=type(e).__name__,
                detail=str(e).replace(str(self.out), "$OUT")[:420],
            )
            with (self.out / "retries.jsonl").open("ab") as f:
                f.write(encode(row) + b"\n")

    def model(self, k, name):
        return self.out / "models" / k / name

    def weight(self, k, name, data):
        check(
            self.input.phase == "train"
            or (
                self.input.phase == "dev"
                and name in ("v2.head", "no_history.head", "no_config.head", "no_mechanics.head",
                             "no_targets.head", "proposal.head")
            ),
            "weights locked",
        )
        file = self.model(k, name)
        sha = hashlib.sha256(data).hexdigest()
        prior = self.state["specs"][k]["files"].get(name)
        check(prior is None or prior == sha, "immutable actor")
        atomic(file, data)
        self.state["specs"][k]["files"][name] = sha
        return sha

    def measure(self, t):
        if self.remaining() <= 4:
            raise Expired()
        with self.lock:
            self.live += 1
        try:
            for j in range(3):
                try:
                    r = self.pool.call(t)
                    break
                except (TimeoutError, OSError, RuntimeError, ValueError) as e:
                    self.fault("sim:" + t.profile.stem, e)
                    if j >= 2 or self.remaining() <= 10:
                        raise
            check(not r.controls, "unexpected CF")
            with self.lock:
                self.active_cpu += r.cpu
            return r
        finally:
            with self.lock:
                self.live -= 1

    def submit(self, jobs):
        todo = []
        for t in jobs:
            f = self.executor.submit(self.measure, t)
            f.sim_task = t
            todo.append(f)
        return todo

    def join(self, futures):
        try:
            data = [f.result() for f in futures]
            # Commit counters only for whole joined jobs. Prefetching never
            # doubles the published count on recovery.
            with self.lock:
                for f, r in zip(futures, data):
                    check(not hasattr(f, "credited"), "double join")
                    f.credited = True
                    t = f.sim_task
                    key = t.profile.parent.name
                    phase = self.input.phase
                    self.counts.update(
                        batches=1,
                        episodes=t.count,
                        sim_cpu=r.cpu,
                        observations=r.decisions,
                        queries=0 if r.metrics is None else int(r.metrics["queries"].sum()),
                        labels=0 if r.metrics is None else int(r.metrics["labels"].sum()),
                    )
                    self.counts[t.mode] += t.count
                    heats = t.count if t.takeover else 1
                    self.counts["warmups"] += heats
                    self.counts[f"{key}/{phase}_warmups"] += heats
                    if t.takeover:
                        context = (
                            t.profile,
                            t.base,
                            t.count,
                            t.targets,
                            t.seconds,
                            t.lust,
                            t.lag_ms,
                            t.potion,
                            t.waves,
                            t.takeover,
                        )
                        prefix = hashlib.sha256(
                            b"".join(
                                r.metrics[v].tobytes()
                                for v in (
                                    "takeover_time",
                                    "prefix_damage",
                                    "prefix_calls",
                                    "prefix_potion_used",
                                )
                            )
                        ).digest()
                        if context in self.prefix_hashes:
                            check(
                                self.prefix_hashes[context] == prefix,
                                "mismatched training or evaluation prefix",
                            )
                            self.counts["verified_prefixes"] += t.count
                        else:
                            self.prefix_hashes[context] = prefix
                        self.counts[f"{key}/{phase}_takeover"] += t.count
                    self.counts[t.record + "_games"] += t.count
                    self.counts[f"{key}/{phase}"] += t.count
                    self.counts[f"{key}/{phase}_batches"] += 1
                    self.counts[f"{key}/{phase}_{t.mode}"] += t.count
                    self.counts[f"{key}/{phase}_{t.record}_games"] += t.count
                    self.counts[f"{key}/{phase}_cpu"] += r.cpu
            return data
        except BaseException:
            for f in futures:
                f.cancel()
            raise

    def run(self, jobs):
        return self.join(self.submit(jobs))

    def fit(self, parents, episodes, seed, **kwargs):
        from .learner import fit_specialists
        import torch

        check(self.input.phase == "train" and "dev_lock" not in self.state, "improper fitting split")
        started = clock()
        before = self.active_cpu
        last = None
        for attempt in range(3):
            try:
                if self.smoke:
                    kwargs["steps"] = min(2, kwargs.get("steps", 2))
                heads, metrics = fit_specialists(
                    parents, episodes, self.device, seed, batch_size=self.batch_size, **kwargs
                )
                if self.device == "cuda":
                    torch.cuda.synchronize()
                check(
                    set(heads) == set(episodes)
                    and not metrics["student"]
                    and not metrics["shared"]
                    and not metrics["counterfactuals"]
                    and not metrics["distill_steps"],
                    "unexpected learner mode",
                )
                delay = clock() - started
                self.state["fit_s"] += delay
                self.state["fit_calls"] += 1
                self.state["fit_overlap"] += max(0, self.active_cpu - before)
                return heads, dict(metrics, fit_s=delay, batch=self.batch_size)
            except torch.cuda.OutOfMemoryError as e:
                last = e
                self.fault("GPU memory", e)
                self.batch_size = max(32, self.batch_size // 2)
                self.state["batch_ceiling"] = self.batch_size
                torch.cuda.empty_cache()
        raise last
