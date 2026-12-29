"""One finite, restartable Colab run. Only the uniquely named owned session is addressed."""

from __future__ import annotations
import argparse, datetime, fcntl, json, os, re, secrets, subprocess, time, zipfile
from pathlib import Path
from ..design import atomic, check, digest, read, save, encode
from .sync_node import h
from .bundle import blocks

HERE = Path(__file__).resolve().parent
ACCELERATORS = [
    ("H100", True), ("H100", False), ("A100", True), ("A100", False),
    ("G4", True), ("G4", False), ("L4", False), ("T4", True), ("T4", False)
]
SENSITIVE = {"pilot_complete", "complete", "error"}


def report(name, **fields):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(stamp, name, json.dumps(fields, ensure_ascii=False, separators=(",", ":")), flush=True)


def summary(text):
    if "precondition failed" in text:
        return "capacity"
    if "Backend rejected" in text:
        return "entitlement"
    if "timed out" in text or "Timeout" in text:
        return "timeout"
    if "not found" in text:
        return "not_found"
    if "HTTP 50" in text:
        return "unavailable"
    return "other"


def unpack_checkpoint(root, raw, details):
    """Reject unsafe paths and verify the complete incremental index, including prior files."""
    with zipfile.ZipFile(raw) as z:
        data = z.read("index.json")
        check(h(data) == details["index"], "checkpoint index digest")
        index = json.loads(data)
        check(len(index) == details["count"] and len(index) < 200000, "invalid checkpoint index")
        seen = set()
        for name in index:
            p = Path(name)
            check(
                name == p.as_posix()
                and not p.is_absolute()
                and ".." not in p.parts
                and len(p.parts) <= 7
                and p.parts[0]
                in ("node.json", "platform.json", "smoke", "run", "node.log", "smoke.log", "run.log")
                and not (root / name).is_symlink()
                and (root / name).resolve().is_relative_to(root.resolve()),
                "path",
            )
        # Commit state last. A transfer interrupted before state replacement is
        # resumable from the same remote snapshot and the previous valid state.
        for name in sorted(z.namelist(), key=lambda x: x == "run/state.json"):
            if name == "index.json":
                continue
            check(name in index and name not in seen, "unknown object")
            seen.add(name)
            raw = z.read(name)
            check(h(raw) == index[name], "changed object")
            atomic(root / name, raw)
        for name, expected in index.items():
            if name not in seen:
                check(digest(root / name) == expected, "missing checkpoint history")
    return index


class Campaign:
    def __init__(self, folder, cli):
        self.folder = Path(folder).resolve()
        self.cli = str(Path(cli).expanduser())
        self.delivery = read(self.folder / "delivery.json")
        if (self.folder / "resume-delivery.json").is_file():
            self.delivery = read(self.folder / "resume-delivery.json")
        self.logs = self.folder / "private"
        self.logs.mkdir(exist_ok=True, mode=0o700)
        self.path = self.logs / "session.json"
        if self.path.is_file():
            self.control = read(self.path)
        else:
            suffix = secrets.token_hex(6)
            self.control = dict(
                name="relay-gen3-" + suffix,
                tag="relay-m3-" + suffix,
                phase="ready",
                protocol=self.delivery["protocol"],
                last=0,
                attempts=[],
                usage=[],
                sent=[],
                restores=0,
            )
            self.persist()
        self.tag = self.control["tag"]
        check(
            re.fullmatch(r"relay-gen[23]-[0-9a-f]{12}", self.control["name"])
            and re.fullmatch(r"relay-m[23]-[0-9a-f]{12}", self.tag)
            and self.control["protocol"] == self.delivery["protocol"],
            "session identity",
        )

    def persist(self, **fields):
        self.control.update(fields)
        save(self.path, self.control)

    def host_event(self, what):
        """Local transport history, with no account or connection identifiers."""
        with (self.folder / "host_events.jsonl").open("ab") as stream:
            stream.write(encode(dict(event=what, utc=time.time(),
                                     phase=self.control["phase"], snapshot=self.control["last"])) + b"\n")

    def cli_call(self, method, args=(), timeout=120, *, owned=True):
        check(
            method in ("new", "status", "usage", "stop", "upload", "download", "exec", "sessions"),
            "invalid CLI operation",
        )
        cmd = [self.cli, method]
        if owned:
            cmd.extend(["-s", self.control["name"]])
        cmd.extend(str(a) for a in args)
        env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT="100", COLUMNS="350", NO_COLOR="1")
        try:
            v = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=env,
                stdin=subprocess.DEVNULL,
            )
            code = v.returncode
            text = v.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as ex:
            code = 124
            text = (ex.stdout or b"").decode("utf-8", "replace") + " timed out"
        # CLI stderr may contain account and transport information. Persist
        # no such output. Only allowlisted structured data is reported.
        if code:
            with (self.logs / "errors.jsonl").open("ab") as f:
                f.write(
                    encode(dict(method=method, epoch=time.time(), uncertainty=summary(text), code=code))
                    + b"\n"
                )
        return code, text

    def usage(self):
        code, value = self.cli_call("usage", owned=False, timeout=80)
        if code:
            return {}
        data = {"utc": time.time()}
        for n, p in [
            ("balance", r"Current balance: ([0-9.]+) compute units"),
            ("rate", r"Usage rate: ([0-9.]+)/hr"),
            ("active", r"Active assignments: ([0-9]+)"),
        ]:
            m = re.search(p, value)
            if m:
                data[n] = float(m.group(1))
        self.control["usage"].append(data)
        self.persist()
        return data

    def unresolved_gpu_absent(self, gpu):
        # An unrelated CPU session may have appeared or stopped mid-request.
        # Never attach to it and never infer ownership from an account count.
        code, text = self.cli_call("sessions", owned=False, timeout=75)
        if code:
            return False
        present = re.findall(r"Hardware: (CPU|T4|G4|L4|A100|H100|V5E1|V6E1)\s*\|", text)
        return (
            "No active sessions found on server." in text
            or bool(present)
            and text.count("Hardware:") == len(present)
            and gpu not in present
        )

    def acquire(self):
        check(self.control["phase"] == "ready", "unexpected launch request")
        before = self.usage()
        offset = self.control.get("skip", 0)
        for gpu, hm in ACCELERATORS[offset:]:
            data = ["--gpu", gpu] + (["--high-mem"] if hm else [])
            report("request", gpu=gpu, high_memory=hm)
            self.persist(phase="allocating", requested=gpu,
                         pending_request=dict(gpu=gpu, high=hm, index=len(self.control["attempts"])))
            code, value = self.cli_call("new", data, timeout=160)
            reason = summary(value) if code else "ready"
            self.control["attempts"].append(dict(gpu=gpu, high=hm, result=reason, utc=time.time()))
            self.persist()
            if code or "Session READY." not in value:
                if reason not in ("capacity", "entitlement"):
                    status = self.cli_call("status", timeout=100)[0]
                    if status:
                        now = self.usage()
                        check(
                            (
                                before.get("active") is not None
                                and before.get("active") == now.get("active")
                            )
                            or self.unresolved_gpu_absent(gpu),
                            "ambiguous allocation; inspect owned runtime before retrying",
                        )
                    else:
                        self.persist(phase="assigned", high_mem=hm)
                        self.usage()
                        return
                report("unavailable", gpu=gpu, reason=reason)
                self.persist(phase="ready")
                continue
            self.persist(phase="assigned", high_mem=hm)
            now = self.usage()
            report("assigned", gpu=gpu, high_memory=hm, rate=now.get("rate"))
            return
        raise RuntimeError("no accelerator currently allocated")

    def transfer(self, method, args, tries=4):
        for t in range(tries):
            code, text = self.cli_call(method, args, timeout=190)
            if not code:
                return
            report("transport_retry", method=method, reason=summary(text), attempt=t + 1)
            if t + 1 < tries:
                time.sleep(2 + t * 3)
        raise RuntimeError("failed transport " + method)

    def execute(self, src, timeout=160, *, grace=45, receipt=None):
        script = self.logs / "remote.py"
        atomic(script, src.encode())
        for j in range(3):
            code, text = self.cli_call("exec", ["-f", script, "--timeout", timeout], timeout=timeout + grace)
            if not code:
                matches = re.findall(r"RELAY_NODE_RESULT\s+(\{[^\n]+\})", text)
                if matches:
                    return json.loads(matches[-1])
            # A kernel reply may be lost after a successful atomic snapshot.
            # Fetch its content-indexed receipt through the file channel
            # before reissuing the idempotent snapshot request.
            if receipt is not None:
                found = self.lookup_receipt(receipt)
                if found is not None:
                    report("receipt_recovered", id=receipt)
                    return found
            # Isolated diagnostics only. Never echo full remote exception text.
            names = re.findall(
                r"(?:^|\s)(ValueError|AssertionError|OSError|FileNotFoundError|RuntimeError|TypeError|ModuleNotFoundError|ImportError|PermissionError|SyntaxError):",
                text,
                re.M,
            )
            report("rpc_retry", attempt=j + 1, reason=names[-1] if names else summary(text))
            if j < 2:
                time.sleep(3 + j * 4)
        raise RuntimeError("remote rpc failed")

    def upload(self):
        for archive in self.delivery["archives"]:
            for part in archive["parts"]:
                name = part["name"]
                if name in self.control["sent"]:
                    continue
                file = self.folder / "payload" / name
                check(digest(file) == part["sha"], "local payload")
                self.transfer("upload", [file, "/content/" + self.tag + "-" + name])
                self.control["sent"].append(name)
                self.persist()
                report("part", index=len(self.control["sent"]), bytes=part["bytes"])
        self.persist(phase="uploaded")

    def start(self, relaunch=False):
        src = (HERE / "install_node.py").read_text()
        src += f"\nresult=install('/content',{self.tag!r},{self.delivery!r},relaunch={relaunch!r})\n"
        src += "print('RELAY_NODE_RESULT',json.dumps(result,separators=(',',':')))\n"
        out = self.execute(src, 270)
        check(out["installed"], "incomplete install")
        self.persist(phase="live")
        report("started", duplicate=out["duplicate"])

    def lookup_receipt(self, number):
        check(type(number) is int and number > 0, "snapshot number")
        target = self.logs / f"receipt-{number:04d}.json"
        target.unlink(missing_ok=True)
        remote = f"/content/{self.tag}/snapshots/{number:04d}.json"
        code, _ = self.cli_call("download", [remote, target], timeout=22)
        if code or not target.is_file() or target.stat().st_size > 1024 * 1024:
            return None
        try:
            value = read(target)
            if (isinstance(value, dict) and value.get("id") == number
                    and value.get("since") == number - 1
                    and isinstance(value.get("parts"), list) and value["parts"]
                    and re.fullmatch("[0-9a-f]{64}",value.get("index",""))):
                return value
        except (TypeError, OSError, ValueError):
            pass
        return None

    def rpc(self, expr, timeout=16, *, receipt=None):
        setup = "\nroot=Path('/content')/" + repr(self.tag) + "\n"
        src = (
            (HERE / "sync_node.py").read_text()
            + setup
            + "result="
            + expr
            + "\nprint('RELAY_NODE_RESULT',json.dumps(result,separators=(',',':')))\n"
        )
        return self.execute(src, timeout, grace=12, receipt=receipt)

    def poll(self):
        status = self.rpc("poll(root)")
        save(self.folder / "progress.json", status)
        with (self.folder / "monitor.jsonl").open("ab") as f:
            f.write(encode(dict(status, utc=time.time())) + b"\n")
        p = status["progress"]
        report(
            "monitor",
            node=status["node"],
            stage=status["session_phase"],
            gpu=status["device"].get("gpu"),
            workers=status["device"].get("workers"),
            **{
                key: p.get(key)
                for key in (
                    "step",
                    "phase",
                    "s",
                    "trained",
                    "floor",
                    "generation",
                    "episodes",
                    "accepted",
                    "labels",
                    "dev",
                    "test",
                    "retries",
                )
            },
        )
        return status

    def snapshot(self, final=False):
        tail = self.control["last"]
        n = tail + 1
        receipt = self.rpc(f"bundle(root,{self.tag!r},{tail},{n},{final!r})", 65, receipt=n)
        check(receipt["id"] == n and receipt["since"] == tail, "unexpected archive")
        temp = self.folder / "sync"
        temp.mkdir(exist_ok=True)
        joint = temp / "snapshot.zip"
        with joint.open("wb") as z:
            for i, (name, length, expected) in enumerate(receipt["parts"]):
                check(
                    name == f"{self.tag}-r{n:04d}-{i:03d}.bin" and 0 < length <= 9 * 1024**2,
                    "unexpected block",
                )
                part = temp / name
                if not part.exists() or digest(part) != expected:
                    self.transfer("download", ["/content/" + name, part])
                check(part.stat().st_size == length and digest(part) == expected, "bad block")
                z.write(part.read_bytes())
        table = unpack_checkpoint(self.folder / "archive", joint, receipt)
        save(temp / f"{n:04d}.json", receipt)
        save(temp / "current.json", table)
        self.persist(last=n, last_snapshot=time.time(), final=receipt["final"])
        report("checkpoint", id=n, files=len(table), bytes=joint.stat().st_size, final=receipt["final"])
        joint.unlink()
        for name, _, _ in receipt["parts"]:
            (temp / name).unlink()
        if final and not receipt["final"]:
            self.snapshot(final=True)

    def stop(self):
        check(
            self.control["phase"] in ("assigned", "uploaded", "live", "collected", "failure", "stopping"),
            "inactive session",
        )
        self.persist(phase="stopping")
        for i in range(3):
            code, text = self.cli_call("stop", timeout=135)
            if not code and "Session terminated." in text:
                break
            if summary(text) == "not_found" and self.cli_call("status")[0] != 0:
                break
            if i == 2:
                raise RuntimeError("could not confirm release")
        after = self.usage()
        self.persist(phase="released", released=time.time())
        report("released", rate=after.get("rate"))

    def finish(self, end):
        self.snapshot(final=True)
        dest = self.folder / "archive"
        if end == "complete":
            s = read(dest / "run/state.json")
            check(
                s["protocol"] == self.delivery["protocol"]
                and s["artifacts"]["results"] == digest(dest / "run/results.json"),
                "remote artifact identity",
            )
            for k, r in s["specs"].items():
                for f, sha in r["files"].items():
                    check(digest(dest / "run/models" / k / f) == sha, "final weights")
            self.persist(phase="collected", verdict=s["phase"])
        else:
            self.persist(phase="failure", verdict=end)
        self.stop()
        if end != "complete":
            raise RuntimeError("controller failed; inspect private archived diagnostic")

    def recover_runtime(self):
        # Never guess that an allocation failed or touch another session.
        # Resume elsewhere only after the owned name is absent, the assignment
        # count has returned to baseline and the latest ledger is intact.
        history = self.control["usage"]
        check(
            self.control["restores"] < 2 and self.control["last"] > 0 and history,
            "no recoverable checkpoint",
        )
        for _ in range(2):
            code, text = self.cli_call("status", timeout=90)
            check(code and summary(text) == "not_found", "previous session may still be running")
            now = self.usage()
            check(
                "active" in history[0] and now.get("active") == history[0]["active"],
                "allocation count uncertain",
            )
        archive = self.folder / "archive"
        s = read(archive / "run/state.json")
        check(s["phase"] not in ("complete", "expired", "partial"), "terminal checkpoint")
        check(s["protocol"] == self.delivery["protocol"], "incompatible recovery")
        table = read(self.folder / "sync/current.json")
        files = []
        for name, expected in table.items():
            if not name.startswith("run/"):
                continue
            path = archive / name
            check(digest(path) == expected, "changed backup")
            files.append((path, name))
        delivery = read(self.folder / "delivery.json")
        r = self.control["restores"] + 1
        # Keep individual zstd frames below the installer's RAM/size limit.
        # Reload state last so a partial restore is never bootable.
        group, size, index = [], 0, 0
        for path, name in sorted(files, key=lambda row: row[1] == "run/state.json"):
            cost = path.stat().st_size + 4096
            if group and size + cost > 480 * 1024**2:
                delivery["archives"].append(
                    blocks(self.folder / "payload", f"x{r}b{index:03d}", group))
                group, size, index = [], 0, index + 1
            group.append((path, name))
            size += cost
        delivery["archives"].append(blocks(self.folder / "payload", f"x{r}b{index:03d}", group))
        save(self.folder / "resume-delivery.json", delivery)
        self.delivery = delivery
        self.tag = "relay-m3-" + secrets.token_hex(6)
        self.persist(
            phase="ready",
            skip=0,
            last=0,
            sent=[],
            tag=self.tag,
            restores=r,
            last_snapshot=0,
            name="relay-gen3-" + secrets.token_hex(6),
        )
        report("restoring", step=s["serial"], spent=round(s["elapsed"], 1))
        self.acquire()
        self.upload()
        self.start()

    def monitor(self):
        failures = 0
        stopped = 0
        while self.control["phase"] == "live":
            try:
                status = self.poll()
                if status["node"] in SENSITIVE:
                    self.finish(status["node"])
                    return
                if not status["alive"]:
                    stopped += 1
                    if stopped == 2:
                        check(self.control.get("restarts", 0) < 2, "crash protection")
                        self.start(relaunch=True)
                        self.persist(restarts=self.control.get("restarts", 0) + 1)
                        stopped = 0
                else:
                    stopped = 0
                if status["session_phase"] == "run":
                    now = time.time()
                    if now - self.control.get("last_snapshot", 0) >= 300:
                        self.snapshot()
                failures = 0
            except (RuntimeError, TimeoutError, OSError, ValueError, KeyError) as e:
                if self.control["phase"] != "live":
                    raise
                failures += 1
                report("poll_recovery", attempt=failures, category=type(e).__name__)
                if failures >= 4:
                    code, text = self.cli_call("status", timeout=90)
                    if code and summary(text) == "not_found":
                        self.recover_runtime()
                        failures = 0
                    elif failures >= 12:
                        raise RuntimeError("status unresolved, reattach to the same owned session") from e
                    else:
                        report("reattaching", owned=not code, attempt=failures)
            time.sleep(22 if not self.control["last"] else 49)

    def run(self):
        if self.control["phase"] == "allocating":
            pending = self.control.get("pending_request")
            attempts = self.control["attempts"]
            gpu = self.control["requested"]
            if pending is None:
                # Older receipts predate the durable in-flight marker. Never
                # attribute the current request to a different accelerator.
                if attempts and attempts[-1]["gpu"] == gpu:
                    pending = dict(gpu=gpu, high=attempts[-1]["high"], index=len(attempts)-1)
                else:
                    fits = [high for model, high in ACCELERATORS if model == gpu]
                    check(len(fits) == 1, "ambiguous interrupted hardware request")
                    pending = dict(gpu=gpu, high=fits[0], index=len(attempts))
            check(pending["gpu"] == gpu and pending["index"] in (len(attempts), len(attempts)-1)
                  and (gpu, pending["high"]) in ACCELERATORS, "changed pending request")
            if not self.cli_call("status")[0]:
                if pending["index"] == len(attempts):
                    attempts.append(dict(gpu=gpu, high=pending["high"], result="ready", utc=time.time()))
                self.persist(phase="assigned", high_mem=pending["high"])
                self.usage()
            else:
                check(self.unresolved_gpu_absent(gpu), "unresolved allocation")
                if pending["index"] == len(attempts):
                    attempts.append(dict(gpu=gpu, high=pending["high"], result="interrupted", utc=time.time()))
                last = attempts[-1]
                check(
                    last["gpu"] == gpu and last["high"] == pending["high"] and last["result"] != "ready",
                    "unresolved allocation",
                )
                start = ACCELERATORS.index((last["gpu"], last["high"])) + 1
                report("unavailable", gpu=last["gpu"], reason=last["result"])
                self.persist(phase="ready", skip=start)
        if self.control["phase"] == "ready":
            self.acquire()
        if self.control["phase"] == "assigned":
            self.upload()
        if self.control["phase"] == "uploaded":
            self.start()
        if self.control["phase"] == "live":
            self.monitor()
        if self.control["phase"] in ("collected", "stopping", "failure"):
            self.stop()
        check(
            self.control["phase"] == "released"
            and self.control.get("verdict") in ("complete", "partial", "expired"),
            "not closed successfully",
        )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "action",
        choices=("run", "poll", "checkpoint", "stop", "monitor", "relaunch"),
        nargs="?",
        default="run",
    )
    p.add_argument("--cli", default="~/.local/bin/relay-colab")
    args = p.parse_args()
    with (args.folder / ".owner").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c = Campaign(args.folder, args.cli)
        if args.action == "run":
            c.host_event("linux_manager_attached")
            try:
                c.run()
            finally:
                c.host_event("linux_manager_exit")
        if args.action == "poll":
            c.poll()
        if args.action == "checkpoint":
            c.snapshot()
        if args.action == "stop":
            c.stop()
        if args.action == "monitor":
            c.monitor()
        if args.action == "relaunch":
            c.start(relaunch=True)


if __name__ == "__main__":
    main()
