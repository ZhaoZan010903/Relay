"""Report the frozen experiment without using results for checkpoint selection."""

from __future__ import annotations
import csv, io, json, zipfile
import numpy as np
from .design import check, digest, save, atomic, encode, Scene
from .evaluation import read_results, PREFIX
from .scores import paired, aggregate


def export(out, k, r, protocol):
    """A single deployment archive. The frozen prior and its correction have one action output."""
    path = out / "actors" / (k + ".relay")
    stream = io.BytesIO()
    files = {name: r["files"][name] for name in ("v1.rly", "v2.head")}
    with zipfile.ZipFile(stream, "w") as z:
        for name, h in files.items():
            p = out / "models" / k / name
            check(digest(p) == h, "export mismatch")
            z.writestr(zipfile.ZipInfo(name), p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(
            zipfile.ZipInfo("manifest.json"),
            encode(
                dict(
                    version=2,
                    kind="single-mlp",
                    key=k,
                    protocol=protocol,
                    parts=files,
                    selected=r["dev"]["chosen"],
                )
            ),
        )
    atomic(path, stream.getvalue())
    return dict(
        path=path.relative_to(out).as_posix(),
        sha=digest(path),
        bytes=path.stat().st_size,
        weights=sum((out / "models" / k / n).stat().st_size for n in files),
    )


def evaluate_metrics(stats, values, scene):
    m = stats["v2"].reshape(-1)
    v = stats["v1"].reshape(-1) if "v1" in stats else None
    info = {}
    for role, data in [("v2", m), ("v1", v)]:
        if data is None:
            continue
        infer = int(data["inference_count"].sum())
        total_ns = int(data["inference_ns"].sum())
        lost = data["overflow"].sum(axis=0)
        credit = data["gained"].sum(axis=0)
        info[role] = dict(
            infer=infer,
            ns=total_ns,
            ns_per=total_ns / max(1, infer),
            actions=int(data["actions"].sum()),
            waits=int(data["waits"].sum()),
            forced=int(data["forced"].sum()),
            overflow=lost.tolist(),
            gain=credit.tolist(),
            waste=(lost / np.maximum(credit + lost, 1.0)).tolist(),
            potions=int(data["potion_used"].sum()),
            waves=int(np.sum(data["wave_time"] >= 0)),
        )
    if scene.takeover:
        for k in PREFIX:
            check(
                all(np.array_equal(data[k], stats["native"][k]) for data in stats.values()),
                "prefix mismatch",
            )
        initial = stats["native"]["prefix_damage"]
        base = values["native"] * scene.seconds - initial
        new = values["v2"] * scene.seconds - initial
        info["suffix_gain"] = float(new.sum() / base.sum() - 1) if base.sum() > 0 else None
        info["prefix_cases"] = len(m)
    return info


def cells(out, s, split, report):
    extra = split == "extra"
    if split + "_lock" not in s:
        return
    full = s[split + "_done"] == s[split + "_target"]
    for row, vals, metrics in read_results(out, s, split, allow_partial=True):
        k = row["key"]
        scene = Scene.load(row["scene"])
        dev = s["specs"][k]["dev"]
        a = vals["native"]
        cmp = paired(
            a,
            vals["v2"],
            row["seeds"],
            s["family"],
            dev["sd"],
            stride=row["stride"],
            eligible=(not extra and not report["dry"] and full),
        )
        cmp.update(
            cid=scene.cid,
            uid=scene.uid,
            kind=row["kind"],
            hero=row["hero"],
            scene=row["scene"],
            dps={name: float(data.mean()) for name, data in vals.items()},
            gains={
                name: float(data.mean() / a.mean() - 1)
                for name, data in vals.items()
                if name != "native"
            },
            metrics=evaluate_metrics(metrics, vals, scene),
        )
        check(abs(cmp["gain"] - cmp["gains"]["v2"]) < 1e-9, "independent arithmetic")
        report["specs"][k][split].append(cmp)
        report["specs"][k]["scored"][split] += len(row["seeds"]) * len(row["calls"]) * row["n"]


def utilization(out):
    meter = out / "resources.jsonl"
    rows = []
    if meter.exists():
        for line in meter.read_bytes().splitlines():
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeDecodeError):
                pass
    result = {}
    for name in ["tree_pct", "gpu_pct", "watts", "vram_mib", "total_mib", "maxrss_kib", "free_gib"]:
        x = [r[name] for r in rows if name in r]
        if x:
            result[name] = dict(
                mean=float(np.mean(x)), max=float(max(x)), min=float(min(x)), count=len(x)
            )
    return result


def summarize(out, state, plan):
    stages = state["hardware"]
    boundaries = [d["start_s"] for d in stages] + [state["elapsed"]]
    capacity = sum(d["workers"] * (boundaries[i + 1] - boundaries[i]) for i, d in enumerate(stages))
    report = dict(
        version=2,
        scope=plan["architecture"],
        dry=plan["dry"],
        protocol=state["protocol"],
        source=state["source"],
        hardware=state["hardware"],
        seconds=state["elapsed"],
        utilization=utilization(out),
        simulation_cpu=dict(
            seconds=state["counts"]["sim_cpu"],
            worker_seconds=capacity,
            fraction=state["counts"]["sim_cpu"] / max(capacity, 1e-8),
        ),
        stages=state["stages"],
        counts=state["counts"],
        criteria=plan["gate"],
        status=state["phase"],
        specs={},
        ranking=[],
    )
    complete = bool(state.get("test_target") and state["test_done"] == state["test_target"])
    report["full"] = complete
    for k, st in state["specs"].items():
        counts = state["counts"]
        rec = dict(
            metric=plan["specs"][k]["metric"],
            generation=st["generation"],
            scored={"test": 0, "extra": 0},
            accepted=st["accepted"],
            labels=st["labels"],
            training=len(st["scout"]),
            test=[],
            extra=[],
            histories=st["history"],
            fallback=st.get("dev", {}).get("fallback"),
            selected=st.get("dev", {}).get("chosen"),
            counts={name.split("/")[1]: v for name, v in counts.items() if name.startswith(k + "/")},
        )
        if "v2.head" in st["files"]:
            rec["model"] = export(out, k, st, state["protocol"])
        report["specs"][k] = rec
    cells(out, state, "test", report)
    cells(out, state, "extra", report)
    for k, r in report["specs"].items():
        check(sum(r["scored"].values()) == r["counts"].get("test", 0), "incorrect validation counts")
        points = r["test"]
        if not points:
            continue
        core = [v for v in points if v["kind"] != "low"]
        groups = {key: [v for v in points if v["kind"] == key] for key in {v["kind"] for v in points}}
        groups.update(
            in_domain=core,
            ordinary=[v for v in points if not v["scene"]["takeover"]],
            takeover=[v for v in points if v["scene"]["takeover"]],
            waves=[v for v in points if v["scene"]["waves"]],
            fixed=[v for v in points if not v["scene"]["waves"]],
            one=[v for v in points if v["scene"]["n"] == 1 and not v["scene"]["waves"]],
        )
        r["groups"] = {name: aggregate(g) for name, g in sorted(groups.items())}
        r["all"] = aggregate(points)
        r["supplemental"] = aggregate(r["extra"])
        r["v1"] = float(np.mean([c["gains"]["v1"] for c in points]))
        r["ablation"] = {}
        if "previous" in points[0]["gains"]:
            r["previous"] = float(np.mean([c["gains"]["previous"] for c in points]))
        if "proposal" in points[0]["gains"]:
            r["proposal"] = float(np.mean([c["gains"]["proposal"] for c in points]))
        for f in ("no_history", "no_config", "no_mechanics", "no_targets"):
            vals = [v["gain"] - v["gains"][f] for v in points if f in v["gains"]]
            if vals:
                r["ablation"][f] = dict(n=len(vals), delta=float(np.mean(vals)))
        r["worst_case"] = min(points, key=lambda x: x["gain"])["cid"]
        r["ns_per_inference"] = sum(c["metrics"]["v2"]["ns"] for c in points) / max(
            1, sum(c["metrics"]["v2"]["infer"] for c in points)
        )
        report["ranking"].append(k)
    report["ranking"].sort(
        key=lambda k: (report["specs"][k]["metric"] == "raid_dps", -report["specs"][k]["all"]["gain"])
    )
    report["all"] = aggregate([c for r in report["specs"].values() for c in r["test"]])
    return report


def write_report(out, report):
    save(out / "results.json", report)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "spec",
            "metric",
            "train",
            "dev",
            "test",
            "extra",
            "pairs",
            "generation",
            "accepted",
            "selected",
            "v1",
            "v2",
            "ci_low",
            "ci_high",
            "worst",
            "p10",
            "drop_rate",
            "unseen_talent",
            "unseen_equipment",
            "joint",
            "low",
            "midfight",
            "ns_per_decision",
            "eligible",
            "passed",
            "all_tested",
        ]
    )
    for k in report["ranking"]:
        r = report["specs"][k]
        a = r["all"]

        def value(name, groups=r["groups"]):
            return (groups.get(name) or {}).get("gain")

        writer.writerow(
            [
                k,
                r["metric"],
                *(r["counts"].get(q, 0) for q in ("train", "dev")),
                r["scored"]["test"],
                r["scored"]["extra"],
                a["pairs"],
                r["generation"],
                r["accepted"],
                r["selected"],
                r["v1"],
                a["gain"],
                *a["ci95"],
                a["worst"],
                a["p10"],
                a["drop_rate"],
                *[value(q) for q in ("talent", "gear", "joint", "low", "takeover")],
                r["ns_per_inference"],
                a["formal"],
                a["passed"],
                report["full"],
            ]
        )
    atomic(out / "ranking.csv", stream.getvalue().encode())


def publish(run):
    s = run.state
    s["elapsed"] = run.elapsed()
    partial = bool(s.get("test_target", 0) != s["test_done"] or not s.get("test_target"))
    output = summarize(run.out, s, run.input.plan)
    output["status"] = "partial" if partial else "complete"
    output["seconds"] = run.elapsed()
    write_report(run.out, output)
    s["artifacts"]["results"] = digest(run.out / "results.json")
    s["artifacts"]["ranking"] = digest(run.out / "ranking.csv")
    run.advance(output["status"])
