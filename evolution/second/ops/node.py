"""Run one smoke test followed by a single finite production budget on an allocated VM."""

from __future__ import annotations
import argparse, os, subprocess, sys, time, signal
from pathlib import Path
from ..design import check, digest, read, save, protocol_valid, LEADS


def status(name, **details):
    save(Path("node.json"), dict(phase=name, utc=time.time(), pid=os.getpid(), **details))
    print("NODE", name, round(time.time()), flush=True)


def hardware(device):
    import numpy as np
    import scipy
    import torch
    from ..runtime import capacity, memory_gib
    from ..scores import verify_gate

    verify_gate()
    accelerator = "CPU"
    if device == "cuda":
        check(torch.cuda.is_available(), "no GPU")
        accelerator = torch.cuda.get_device_name(0)
        torch.use_deterministic_algorithms(True)
        x = torch.ones((64, 64), device="cuda", requires_grad=True)
        (x @ x).mean().backward()
        check(torch.isfinite(x.grad).all().item(), "GPU check failed")
        del x
        torch.cuda.empty_cache()
    value = dict(
        gpu=accelerator,
        workers=capacity(0),
        ram=memory_gib(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        scipy=scipy.__version__,
        python=sys.version.split()[0],
    )
    save(Path("platform.json"), value)
    return value


def invoke(panel, out, device, seconds, workers, *, resume=False, limit=1200):
    cmd = [
        sys.executable,
        "-Bu",
        "-m",
        "evolution.second.controller",
        "--engines",
        "engines",
        "--panel",
        panel,
        "--out",
        out,
        "--device",
        device,
        "--seconds",
        str(seconds),
        "--workers",
        str(workers),
    ]
    if resume:
        cmd.append("--resume")
    with Path(out + ".log").open("ab") as stream:
        child = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return child.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            return 124


def start(opts):
    root = Path.cwd()
    check(digest(root / "panel/protocol.json") == opts.protocol, "wrong environment")
    meta = read(root / "panel/protocol.json")
    check(protocol_valid(meta) and opts.seconds == meta.get("budget_s", 7200), "budget mismatch")
    check(not meta["dry"] and len(meta["specs"]) == 27, "not a full roster")
    check(read(root / "pilot/protocol.json")["dry"], "invalid smoke")
    statefile = Path("run/state.json")
    if statefile.is_file() and read(statefile)["phase"] in ("complete", "partial", "expired"):
        status("complete", outcome=read(statefile)["phase"])
        return 0
    status("preflight")
    hw = hardware(opts.device)
    for k, sha in meta["engines"].items():
        check(digest(Path("engines") / ("simc-" + k)) == sha, "engine digest")
    if not statefile.exists() and not Path("smoke/results.json").exists():
        status("smoke", hardware=hw)
        err = invoke(
            "pilot", "smoke", opts.device, 1200, hw["workers"], resume=Path("smoke/state.json").exists()
        )
        check(err == 0, "pilot failed")
    if not statefile.exists():
        info = read(Path("smoke/results.json"))
        med = read(Path("smoke/state.json"))
        check(
            info["dry"]
            and info["full"]
            and info["status"] == "complete"
            and set(info["specs"]) == set(read(root / "pilot/protocol.json")["specs"])
            and (meta["protocol"] < 5 or set(LEADS) <= set(info["specs"]))
            and all(r["generation"] for r in info["specs"].values())
            and med["counts"]["labels"] > 0,
            "pilot coverage",
        )
        for k, r in info["specs"].items():
            check(
                digest(root / "smoke" / r["model"]["path"]) == r["model"]["sha"], "exported pilot model"
            )
        check(med["protocol"] == digest(root / "pilot/protocol.json"), "pilot identity")
    if opts.pilot_only:
        status("pilot_complete", hardware=hw)
        return 0
    check(opts.device == "cuda" and opts.seconds in (7200, 28800), "production budget")
    if not statefile.exists() and meta.get("compare_proposal"):
        from .roster_probe import exercise
        # Run this once, entirely on TRAIN and dedicated QA seeds. It neither
        # consumes a training seed nor writes a production model or statistic.
        status("cross_mode", hardware=hw)
        cross = exercise(root / "panel", root / "engines", root / "smoke" / "coverage.json",
                         workers=hw["workers"], models=root / "smoke" / "models", resume=True)
        check(cross["complete"] and cross["checked"] == sum(meta["train_size"].values())
              and all(cross["summary"][k]["source"] == "pilot" for k in LEADS), "partial audit")
    status("training", hardware=hw, start_wall=time.time())
    for attempt in range(3):
        spent = 0.0
        if statefile.exists():
            s = read(statefile)
            spent = s["elapsed"]
            if Path("run/meter.json").exists():
                spent = max(spent, read(Path("run/meter.json"))["s"])
            if s["phase"] in ("complete", "partial", "expired"):
                break
        err = invoke(
            "panel",
            "run",
            opts.device,
            opts.seconds,
            hw["workers"],
            resume=statefile.exists(),
            limit=max(35, opts.seconds - spent + 35),
        )
        if err == 0:
            break
        if err not in (-9, 137, 124, 75) or attempt >= 2:
            raise RuntimeError("production controller exited " + str(err))
        hw["workers"] = max(1, hw["workers"] * 2 // 3)
        status("recovering", hardware=hw, attempt=attempt + 1)
    s = read(statefile)
    check(
        s["phase"] in ("complete", "partial", "expired")
        and digest(Path("run/results.json")) == s["artifacts"]["results"],
        "failed closure",
    )
    status("complete", outcome=s["phase"], hardware=hw, budget_s=s["elapsed"])
    return 0


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", required=True)
    p.add_argument("--seconds", type=int, default=28800)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--pilot-only", action="store_true")
    opts = p.parse_args()
    try:
        return start(opts)
    except BaseException as e:
        status("error", category=type(e).__name__)
        raise


if __name__ == "__main__":
    sys.exit(main())
