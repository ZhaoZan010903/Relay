"""Publish a conservative allowlist of local deliverables. Never distribute a control directory."""

from __future__ import annotations
from pathlib import Path
from io import StringIO
import csv
import re
import zipfile
from .evidence import finalize, ROOT, DANGER
from .workbook import ranking
from ..design import atomic, digest, check

EXTRA = (
    "rotation_lab/__init__.py",
    "rotation_lab/config/subtlety.json",
    *(
        "rotation_lab/" + p + ".py"
        for p in ("scenarios", "statistics", "trial", "catalogue", "team_streams")
    ),
    *(
        "evolution/arena/" + p + ".py"
        for p in ("__init__", "engine", "learn", "build", "profiles", "parity")
    ),
    "combat_ai/policy.hpp",
    "engine_bridge/install.py",
    "engine_bridge/agent.inc",
    "engine_bridge/targets.inc",
    "engine_bridge/generic/__init__.py",
    "engine_bridge/generic/install.py",
)


def sources(folder, dry):
    entries = {p: ROOT / p for p in EXTRA}
    for p in sorted((ROOT / "engine_bridge/generic").glob("*.inc")):
        entries[p.relative_to(ROOT).as_posix()] = p
    for p in sorted((ROOT / "evolution/second").rglob("*")):
        if (
            p.suffix in (".py", ".sh", ".md", ".txt", ".hpp", ".cpp", ".inc", ".html", ".js", ".css")
            and p.is_file()
        ):
            entries[p.relative_to(ROOT).as_posix()] = p
    entries["COPYING"] = (ROOT / "LICENSE")
    entries["README.md"] = (
        """# Relay 第三代增量源码

这份源码用于现有 Relay 工程，入口见 [开发说明](evolution/second/README.md)。请在版本管理下合并。原工程的历史模型、SimC 源码、对象文件、固定配置与基准二进制不随增量源码分发。未包含云端登录凭据。

若只需用 C++20 加载权重和回放样本，使用 Models 包即可。若只需复核结果，请使用 Evidence 包内独立的 verify.py，运行不依赖本源码包。

本版扩展了技能与目标选择、专精状态观测和与上一轮的配对复核。云端训练代码以复核包内的 campaign/src 快照为准。启动新训练的脚本会申请 Colab 资源，单独复核无需联网。
"""
    ).encode()
    return finalize(entries, "Relay-Gen3-Source" + ("-QA" if dry else ""), folder)


def board(d):
    out = StringIO()
    w = csv.writer(out)
    w.writerow(
        (
            "专精",
            "模型名",
            "计分口径",
            "训练场数",
            "PPO场数",
            "开发场数",
            "主盲测场数",
            "独立复测场数",
            "有效DAgger标签",
            "搜索代数",
            "采纳次数",
            "训练配置数",
            "天赋数",
            "装备签名数",
            "主测配对数",
            "先验相对原版(%)",
            "提交模型相对原版(%)",
            "提交减初代(百分点)",
            "95%下限(%)",
            "95%上限(%)",
            "P10(%)",
            "最差(%)",
            "退化比例(%)",
            "未见天赋(%)",
            "未见装备(%)",
            "联合未见(%)",
            "低装等(%)",
            "中途接管全程(%)",
            "仅接管后(%)",
            "动态增援(%)",
            "最差配置",
            "具备正式资格",
            "正式通过",
            "场景数",
            "开发建议回退初代",
            "仿真内推理均值(微秒)",
            "权重来源",
            "文件SHA256",
            "上轮封存相对原版(%)",
            "本轮新候选相对原版(%)",
            "提交减上轮(百分点)",
            "新候选减上轮(百分点)",
            "沿用上轮权重",
            "新候选来源",
            "提交启用目标选择",
            "训练CPU秒",
            "训练CPU实际占比(%)",
            "训练CPU计划占比(%)",
        )
    )

    def number(v):
        return round(100 * v, 7) if v is not None else ""

    for r in ranking(d):
        a = r["all"]

        def group(key, row=r):
            return number((row["groups"].get(key) or {}).get("gain"))

        w.writerow(
            [
                r["name"],
                r["key"],
                "团队" if r["team"] else "个人",
                r["training"]["games"],
                r["training"]["ppo"],
                r["games"]["dev"],
                r["games"]["test"],
                r["games"].get("extra", 0),
                r["training"]["dagger"],
                r["generations"],
                r["promotions"],
                r["configs"]["train_configs"],
                r["configs"]["talents"],
                r["configs"]["equipment"],
                a["pairs"],
                number(r["v1"]),
                number(a["gain"]),
                number(r["change"]),
                *map(number, a["ci95"]),
                number(a["p10"]),
                number(a["worst"]),
                number(a["drop_rate"]),
                *map(group, ("talent", "gear", "joint", "low", "takeover")),
                number(r["suffix"]),
                group("waves"),
                r["worst"],
                a["formal"],
                a["passed"],
                a["cells"],
                "是" if r["guard"] else "否",
                r["latency_us"],
                r["winner"],
                d["inference"]["records"][r["key"]]["network"],
                number(r.get("previous")), number(r.get("proposal")),
                number((r.get("paired_previous") or {}).get("mean")),
                number((r.get("paired_proposal") or {}).get("mean")),
                "是" if r.get("retained") else "否",
                r.get("proposal_name") or "",
                "是" if r.get("aim_enabled") else "否",
                round(r["cpu"], 3),
                number(r["cpu_share"]), number(r.get("cpu_goal")),
            ]
        )
    rows = list(csv.reader(StringIO(out.getvalue())))
    check(
        len(rows) == 1 + len(d["specs"]) and all(len(v) == len(rows[0]) for v in rows), "CSV field count"
    )
    return out.getvalue().encode("utf-8-sig")


def product(root, folder, d, qa, ev, kit):
    protocol = d["protocol"]
    dry = d["proof"]["dry"]
    check(all(a["protocol"] == protocol for a in (qa, ev, kit)), "release mismatch")
    check(
        qa["html"]["specs"] == kit["models"] == len(d["specs"]) and ev["isolated_verification"],
        "coverage",
    )
    check(dry or d["host"]["status"] == "released", "not released")
    files = {}
    copies = {}
    for name, expected in qa["files"].items():
        src = root / "review" / name
        check(digest(src) == expected, "report changed since QA")
        if name.startswith("Relay-APL."):
            copies["Relay-Gen3." + name.split(".")[-1]] = src.read_bytes()
        if name == "mechanics/report.md":
            # Standalone download. Individual JSON files are relative links
            # only inside the evidence archive, where their siblings exist.
            report = re.sub(r"\[([^\]]+)\]\([a-z0-9_]+\.json\)", r"`\1`", src.read_text())
            report += "\n可在复核包的 `checks/training-probes/` 目录找到逐专精 JSON 和 NPZ 文件。\n"
            copies["Relay-Gen3-Mechanics.md"] = report.encode()
    copies["Relay-Gen3.csv"] = board(d)
    copies["Relay-Gen3-Data.json"] = (root / "review/data.json").read_bytes()
    for name, raw in copies.items():
        check(re.fullmatch(r"Relay-Gen3[-.a-zA-Z]*", name), "name")
        if name.endswith((".md", ".html", ".csv", ".json")):
            check(not DANGER.search(raw), "private information in " + name)
        atomic(folder / name, raw)
        files[name] = digest(folder / name)
    source = sources(folder, dry)
    for part in ev, kit, source:
        name = part["file"]
        p = folder / name
        check(digest(p) == part["sha256"], "archive changed")
        with zipfile.ZipFile(p) as z:
            check(z.testzip() is None and len(set(z.namelist())) == len(z.namelist()), "invalid archive")
        files[name] = part["sha256"]
    report_title = "Relay-Gen3-SHA256SUMS.txt"
    checks = "".join(f"{sha}  {name}\n" for name, sha in sorted(files.items()))
    atomic(folder / report_title, checks.encode())
    files[report_title] = digest(folder / report_title)
    return dict(
        protocol=protocol,
        dry=dry,
        closed=d["closed"],
        files=files,
        source=source,
        tests=qa["html"],
        sheet_count=qa["workbook"]["sheets"],
        evidence_verified=True,
    )
