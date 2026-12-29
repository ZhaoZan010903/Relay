"""Finite synchronous campaign. No cron, daemon, purchases or external callbacks."""

from __future__ import annotations
import argparse, fcntl, os, traceback, sys
from pathlib import Path
from .runtime import Experiment, Monitor, capacity, InterruptedTest, Expired
from .design import Inputs, read, check, save, digest
from . import training, selection, evaluation, publish


def extra(run):
    evaluation.evaluate(run, "extra")
    run.advance("publish")


STAGES = dict(
    boot=training.boot,
    generalize=training.generalize,
    select=selection.starting_pool,
    evolve=selection.evolution,
    freeze_dev=evaluation.freeze_dev,
    dev=evaluation.development,
    freeze_test=evaluation.freeze_test,
    test=evaluation.blind,
    extra=extra,
    publish=publish.publish,
)
DONE = ("complete", "partial", "expired")


def drive(opts):
    root = opts.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".driver").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        present = (root / "state.json").is_file()
        check(not present or opts.resume, "use --resume to continue")
        if present and read(root / "state.json")["phase"] in DONE:
            state = read(root / "state.json")
            check(
                state["protocol"] == digest(opts.panel / "protocol.json")
                and state["artifacts"]["results"] == digest(root / "results.json"),
                "closed result identity",
            )
            print("ALREADY_FINISHED", state["phase"])
            return 0
        for retry in range(3):
            x = Inputs(opts.panel, root, opts.engines)
            resume = (root / "state.json").is_file()
            try:
                with Experiment(
                    x, root, capacity(opts.workers), opts.device, opts.seconds, resume, opts.interrupt_at
                ) as run:
                    s = run.state
                    for part in ("dev", "test"):
                        if part + "_lock" in s:
                            x.unlock(part, s[part + "_lock"])
                    run.init_gpu()
                    with Monitor(run):
                        if not resume:
                            run.commit("start")
                        elif retry:
                            run.commit("recovery", attempt=retry)
                        else:
                            run.commit("resume")
                        while s["phase"] not in DONE:
                            check(s["phase"] in STAGES, "unknown checkpoint stage")
                            if s["phase"] != "publish" and run.remaining() < 12:
                                raise Expired()
                            try:
                                STAGES[s["phase"]](run)
                            except (ValueError, RuntimeError, TimeoutError, OSError) as e:
                                run.fault("driver:" + s["phase"], e)
                                raise
                    print("FINISHED", s["phase"], s["counts"]["episodes"], s["elapsed"], flush=True)
                    return 0
            except InterruptedTest:
                print("TEST_INTERRUPT", flush=True)
                return 75
            except Expired:
                # Only committed results are eligible. Never count half a pair or
                # select a policy from a partially observed development matrix.
                saved = read(root / "state.json")
                saved["phase"] = "expired"
                saved["elapsed"] = run.elapsed()
                report = publish.summarize(root, saved, x.plan)
                publish.write_report(root, report)
                saved["artifacts"]["results"] = digest(root / "results.json")
                save(root / "state.json", saved)
                save(root / "progress.json", {**run.progress(), "phase": "expired"})
                print("EXPIRED", flush=True)
                return 0
            except (RuntimeError, TimeoutError, OSError, ValueError):
                if retry >= opts.retries:
                    raise
                print("RETRY", retry + 1, flush=True)
                traceback.print_exc()
                # Reload committed seeds and models, never advance on a faulty batch.
        raise RuntimeError("recovery limit")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--engines", type=Path, default=Path("build/third-bridge"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seconds", type=int, default=28800)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--retries", type=int, choices=(0, 1, 2), default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--interrupt-at", type=int)
    return drive(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
