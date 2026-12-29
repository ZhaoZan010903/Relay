"""Read-only, offline progress summary. Does not connect to a VM or inspect score files."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def status(folder, *, now=None):
    now = time.time() if now is None else now
    plan = read(folder / "panel/protocol.json")
    if not plan:
        raise ValueError("找不到本轮训练配置")
    session = read(folder / "private/session.json")
    poll = read(folder / "progress.json")
    row = poll.get("progress", {})
    platform = poll.get("device", {})
    run = poll.get("session_phase") == "run"
    total = sum(plan.get("train_size", {}).values())
    data = dict(
        stage=session.get("phase", "staged"),
        node=poll.get("node"),
        device=platform.get("gpu") or session.get("requested"),
        workers=platform.get("workers"),
        attempt_count=len(session.get("attempts", [])),
        snapshots=session.get("last", 0),
        profiles=total,
        budget_s=plan["budget_s"],
        specs=len(plan["specs"]),
        dry=plan.get("dry", False),
        verdict=session.get("verdict"),
    )
    if poll:
        data["poll_age_s"] = max(
            0, round(now - (folder / "progress.json").stat().st_mtime)
        )
    if poll.get("node") == "cross_mode":
        data["profiles_checked"] = row.get("step", 0)
    if run:
        progress = (
            "phase",
            "s",
            "step",
            "episodes",
            "floor",
            "trained",
            "generation",
            "accepted",
            "labels",
            "fit_calls",
            "dev",
            "dev_target",
            "test",
            "test_target",
            "retries",
        )
        data["run"] = {k: row[k] for k in progress if k in row}
        meter = poll.get("meter", {})
        if "s" in meter:
            data["heartbeat_s"] = meter["s"]
        if session.get("phase") == "live" and row.get("s") is not None:
            # A single development matrix commit can take several minutes.
            elapsed = max(row["s"], meter.get("s", 0))
            end = now - data["poll_age_s"] + max(0, plan["budget_s"] - elapsed)
            data["estimated_budget_end"] = datetime.fromtimestamp(
                end, timezone.utc
            ).isoformat(timespec="seconds")
    # The snapshot is normally up to five minutes older than the last progress message.
    # A snapshot has its own timestamp and is never counted twice on reconnection.
    path = folder / "archive/run/state.json"
    if path.exists() and session.get("last", 0):
        state = read(path)
        if session["protocol"] != state["protocol"]:
            raise ValueError("检查点与本轮协议不一致")
        counts = state["counts"]
        cpu = {k: counts.get(k + "/train_cpu", 0.0) for k in plan["specs"]}
        total_cpu = sum(cpu.values())
        summary = {
            "elapsed_s": round(state["elapsed"], 1),
            "cpu_s": round(total_cpu, 2),
            "train_games": sum(counts.get(k + "/train", 0) for k in cpu),
        }
        summary["priorities"] = {
            k: {
                "games": counts.get(k + "/train", 0),
                "share": round(cpu[k] / total_cpu, 5) if total_cpu else None,
                "generations": state["specs"].get(k, {}).get("generation", 0),
            }
            for k, weight in sorted(plan.get("training_cpu", {}).items())
            if weight == 15 and k in cpu
        }
        data["snapshot"] = summary
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(status(cli.parse_args().folder), ensure_ascii=False, indent=2))
