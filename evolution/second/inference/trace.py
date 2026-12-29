"""Optional standalone trajectory for a local character. No test or training seeds."""

from __future__ import annotations

import csv
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np

from ..design import atomic, check, digest, focus_seed, read, save
from .frame import pack_input


def describe(directory, steps, actions, after):
    """Return a table of choices, retaining the actual simultaneous legal set."""
    stream = StringIO(newline="")
    w = csv.writer(stream)
    w.writerow(
        [
            "决策序号",
            "时刻秒",
            "动作编号",
            "策略选择",
            "合法动作数",
            "可选动作",
            "备选第二位",
            "分数差",
            "目标数",
            "资源一比例",
            "资源二比例",
            "嗜血剩余秒",
            "公共冷却剩余秒",
            "技能施法秒",
            "技能GCD秒",
            "完整充能剩余秒",
            "在途数",
            "当前主目标槽",
            "施法目标槽",
            "目标实体号",
            "目标选择类型",
            "合法目标槽",
            "可选目标分数",
            "回放帧",
        ]
    )
    selected, records = [], []
    last = -1.0
    for i, step in enumerate(steps):
        z = step["z"]
        moment = float(z[0])
        check(moment >= last and moment >= 0, "unexpected decision time")
        last = moment
        mask = int(step["mask"])
        check(
            mask.bit_count() > 1 and mask < 1 << len(actions),
            "unexpected mask in decision trace",
        )
        legal = [j for j in range(len(actions)) if (mask >> j) & 1]
        order = sorted(legal, key=lambda j: (-float(step["target"][j]), j))
        choice, alt = order[:2]
        check(choice == step["a"], "greedy decision mismatch")
        margin = float(step["target"][choice]) - float(step["target"][alt])
        current = cast = entity = -1
        slots, scores = [], []
        mode = "旧记录未知"
        if "cast" in step.dtype.names:
            current, cast = int(step["current"]), int(step["cast"])
            bits = int(step["target_mask"][choice])
            slots = [slot for slot in range(8) if bits & (1 << slot)]
            scores = [float(step["target_scores"][t]) for t in slots]
            if slots:
                check(cast in slots, "cast outside legal targets")
                best = max(
                    slots,
                    key=lambda t: (float(step["target_scores"][t]), t == current, -t),
                )
                check(cast == best, "greedy target mismatch")
                entity = int(step["entity"][cast])
                if actions[choice].startswith("target_"):
                    mode = "切换主目标"
                elif current < 0:
                    mode = "指定目标"
                else:
                    mode = "主目标施法" if current == cast else "副目标施法"
            else:
                check(cast == -1, "unexpected cast on a nondirected choice")
                mode = "无敌对目标选择"
        frame = ""
        if moment >= after and len(selected) < 16:
            frame = len(selected)
            selected.append(i)
            records.append(
                dict(
                    frame=frame,
                    step=i,
                    time=moment,
                    action=choice,
                    name=actions[choice],
                    legal=len(legal),
                    current=current,
                    cast=cast,
                    entity=entity,
                    cast_mode=mode,
                    target_slots=slots,
                    target_scores=scores,
                )
            )
        timing = z[64 + 4 * choice : 68 + 4 * choice] if 0 < choice < 32 else ("",) * 4
        w.writerow(
            [
                i,
                moment,
                choice,
                actions[choice],
                len(legal),
                " · ".join(actions[j] for j in legal),
                actions[alt],
                margin,
                int(z[5]),
                z[1],
                z[2],
                z[3],
                z[4],
                *timing,
                current,
                cast,
                entity,
                mode,
                " · ".join(map(str, slots)),
                " · ".join(map(str, scores)),
                frame,
            ]
        )
    atomic(directory / "decisions.csv", stream.getvalue().encode("utf-8-sig"))
    return selected, records


def trajectory(pool, task, panel, key, directory, after, tag, model):
    """An extra deterministic smoke-seed trial, compared against itself without recording."""
    check(
        task.mode == "pure" and task.temperature == 0 and task.head is not None,
        "export requires a greedy policy",
    )
    seed = 30_875_000_000 + focus_seed(key, task.base) % 50_000_000
    trial = replace(task, count=1, base=seed)
    control, observed = pool.run([trial, replace(trial, record="learn")])
    check(
        np.array_equal(control.score, observed.score),
        "recording affected the simulated fight",
    )
    for name in (
        "waits",
        "actions",
        "forced",
        "prefix_calls",
        "prefix_damage",
        "takeover_time",
    ):
        check(
            np.array_equal(control.metrics[name], observed.metrics[name]),
            "different trace " + name,
        )
    schema = read(panel / "bases" / key / "schema.json")
    actions = schema["actions"]
    steps = observed.steps
    selected, records = describe(directory, steps, actions, after)
    files = {"decisions.csv": digest(directory / "decisions.csv")}
    if selected:
        config = np.fromfile(task.static, dtype="<f4")
        check(config.size == 656 and np.all(np.isfinite(config)), "condition vector")
        subset = steps[np.asarray(selected)]
        raw = pack_input(
            [(config, subset, None, None, None)],
            task.width,
            len(actions),
            config.size,
            tag,
        )
        frame = directory / (key + ".frame")
        atomic(frame, raw)
        files[frame.name] = digest(frame)
    out = dict(
        exploratory=True,
        excluded_from_paired_scores=True,
        model=model,
        spec=key,
        label_free_frame=True,
        seed=trial.last_seed,
        recording_parity=True,
        requested_start=after,
        decisions=len(steps),
        takeover=float(control.metrics["takeover_time"][0]),
        forced=int(control.metrics["forced"][0]),
        fingerprint=files,
        recorded=records,
    )
    save(directory / "trace.json", out)
    return dict(
        decisions=len(steps),
        frames=len(selected),
        sha256=digest(directory / "trace.json"),
    )


def validate_tracepack(root, stage, folder):
    """Exercise local character import and compare actual simulation decisions to the exported C++ CLI."""
    from subprocess import run
    from tempfile import TemporaryDirectory

    from ..bridge.engine import DEST
    from ..simulate import compare, locate

    panel, archive, state = locate(root)
    manifest = read(panel / "train/manifest.json")["specs"]
    plan = read(panel / "protocol.json")
    out = folder / "trajectories"
    challenge = dict(
        targets=2,
        seconds=150,
        waves=((24, 30, 3), (110, 32, 2)),
        lag=50,
        takeover=30,
        lust=54,
        potion=False,
        trace_at=50,
    )
    summary = {}
    for index, key in enumerate(sorted(plan["specs"])):
        fixture = manifest[key][0]
        check(
            fixture["kind"] == "s1" and fixture["id"] == "train_000",
            "expected training fixture",
        )
        f = panel / "train" / fixture["profile"]
        check(digest(f) == fixture["profile_sha256"], "training input changed")
        policy = digest(archive / "actors" / (key + ".relay"))
        role = plan["specs"][key]
        stamp = dict(
            schema=3,
            profile=digest(f),
            policy=policy,
            protocol=state["protocol"],
            source=fixture["profile"],
        )
        dst = out / key
        stamp_path = dst / "diagnostic.json"
        if not stamp_path.is_file():
            with TemporaryDirectory(dir=folder) as tmp:
                scene, stats = compare(
                    root,
                    f,
                    Path(tmp) / "paired",
                    DEST,
                    seed=182_000_001_000 + index * 100,
                    fixed_team=role["group"] == "team",
                    n=2,
                    **challenge,
                )
                check(
                    stats["spec"] == key
                    and stats["trace"]["frames"] > 0
                    and stats["policy"] == policy,
                    "paired replay",
                )
                dst.mkdir(parents=True, exist_ok=True)
                for name in ("decisions.csv", "trace.json", key + ".frame"):
                    atomic(dst / name, (scene / name).read_bytes())
                save(
                    stamp_path,
                    dict(
                        stamp=stamp,
                        scene=stats["scene"],
                        trace_at=challenge["trace_at"],
                        trace=stats["trace"]["sha256"],
                    ),
                )
        info = read(stamp_path)
        check(
            info["stamp"] == stamp and info["trace"] == digest(dst / "trace.json"),
            "cached trace changed",
        )
        trace = read(dst / "trace.json")
        check(
            trace["model"] == policy
            and trace["spec"] == key
            and trace["recording_parity"]
            and trace["excluded_from_paired_scores"]
            and trace["decisions"] > 0
            and len(trace["recorded"]) > 0,
            "not a valid diagnostic",
        )
        for name in ("decisions.csv", key + ".frame"):
            check(
                digest(dst / name) == trace["fingerprint"][name], "replay frame changed"
            )
        job = run(
            [
                stage / "build/relay_demo",
                stage / "build/models" / key,
                dst / (key + ".frame"),
                stage / "schema" / (key + ".txt"),
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
        expected = [
            "\t".join(
                map(str, [key, r["frame"], r["action"], r["name"], r["legal"], r["cast"]])
            )
            for r in trace["recorded"]
        ]
        check(expected == job.stdout.splitlines(), "portable decision mismatch " + key)
        summary[key] = dict(
            trace=info["trace"],
            decisions=trace["decisions"],
            frames=len(expected),
            matched=len(expected),
            recorded_at=trace["recorded"][0]["time"],
        )
    result = dict(
        protocol=state["protocol"],
        dry=plan["dry"],
        specs=summary,
        decisions=sum(r["decisions"] for r in summary.values()),
        frames=sum(r["frames"] for r in summary.values()),
        mismatches=0,
    )
    save(folder / "tracepack.json", result)
    print(
        "TRACE",
        len(summary),
        "specs",
        result["decisions"],
        "choices",
        result["frames"],
        "C++ matches",
        flush=True,
    )
    return result
