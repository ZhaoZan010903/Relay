"""Recompute mechanism summaries from archived counters and render a short Chinese report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .checks import require
from .summary import ENH, FROST, NAMES, ROGUE, summarize
from .windows import SCHEMA as WINDOWS, reduce_frames

LABELS = {
    "teacher": "原版",
    "inherited": "继承策略",
    "candidate": "候选策略",
    "proposal": "新候选",
    "v2": "正式提交",
}


def verify(folder):
    report = json.loads((folder / "summary.json").read_bytes())
    require(report["split"] == "train", "unexpected split")
    seen = set()
    for spec, row in report["specs"].items():
        path = folder / (spec + ".npz")
        require(
            row["archive"] == path.name
            and row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(),
            "archive changed " + spec,
        )
        detail = json.loads((folder / (spec + ".json")).read_bytes())
        require(
            all(detail[name] == value for name, value in row.items()),
            "inconsistent summary " + spec,
        )
        require(row["native_equal"] and row["disabled_equal"], "unverified probe")
        with np.load(path, allow_pickle=False) as a:
            arms, scores = a["arms"].tolist(), a["scores"]
            require(a["columns"].tolist() == list(NAMES), "wrong columns")
            require(a["score_arms"].tolist() == ["native", *arms], "arm names changed")
            require(
                set(arms) == set(row["arms"]) and arms[0] == "teacher", "missing arm"
            )
            require(a["counters"].shape == (len(arms), row["rows"], 64), "row count")
            require(
                np.isfinite(scores).all()
                and np.array_equal(scores[:, 0], scores[:, 1]),
                "parity error",
            )
            require(
                len(np.unique(a["profile"])) == row["rows"] == len(a["seed"]),
                "duplicate profile",
            )
            require(
                all(name.startswith("train_") for name in a["profile"]),
                "nontraining character",
            )
            for seed in a["seed"]:
                require(
                    30_833_000_000 < seed < 30_834_000_000 and seed not in seen,
                    "smoke seed reuse",
                )
                seen.add(int(seed))
            for i, name in enumerate(arms):
                source = summarize(a["counters"][i], spec)
                target = row["arms"][name]
                if spec in WINDOWS and "decision_windows" in target:
                    windows = reduce_frames(
                        spec, a["decision_" + name], a["counters"][i, :, 0]
                    )
                    require(
                        windows == target["decision_windows"], "response counts changed"
                    )
                    if spec == ROGUE:
                        for spell in ("garrote", "rupture"):
                            group = [
                                windows[spell + "_" + part]
                                for part in ("main", "secondary")
                            ]
                            for field, suffix in (
                                ("new", "new"),
                                ("refresh", "within_window"),
                                ("before", "before_window"),
                            ):
                                require(
                                    sum(r[field] for r in group)
                                    == target["observations"][spell + "_" + suffix],
                                    "bleed count",
                                )
                require(
                    all(target[k] == v for k, v in source.items()),
                    f"counter mismatch {spec} {name}",
                )
                require(
                    source["totals"]["frames"] == target["observations"]["free"],
                    "free frame mismatch",
                )
    return report


def verify_locked(folder, campaign):
    """Bind descriptive training-only probes to frozen heads without opening test scores."""
    folder, campaign = Path(folder), Path(campaign)
    doc = verify(folder)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(path):
        return json.loads(path.read_bytes())

    panel = campaign / "panel"
    plan = read(panel / "protocol.json")
    run = campaign / ("results" if plan["dry"] else "archive/run")
    lock_path = run / "test.lock.json"
    frozen = read(lock_path)["models"]
    manifest = read(panel / "train/manifest.json")["specs"]
    require(
        doc["test_lock"] == sha(lock_path) == read(run / "state.json")["test_lock"],
        "model lock",
    )
    require(
        doc["protocol"] == sha(panel / "protocol.json")
        and doc["training_manifest"] == sha(panel / "train/manifest.json"),
        "wrong character bank",
    )
    require(set(doc["specs"]) == set(plan["specs"]) == set(frozen), "incomplete replay")
    require(
        doc["seconds"] == 90 and doc["seed_base"] == 30_833_000_000,
        "wrong diagnostic seed",
    )
    require(
        doc["scenes"]
        == [
            [1, []],
            [2, [[19, 21, 3], [54, 20, 2]]],
            [5, []],
            [1, [[18, 29, 7], [56, 19, 2]]],
        ],
        "wrong diagnostic scene",
    )
    for i, key in enumerate(sorted(doc["specs"])):
        group = plan["specs"][key]["group"]
        require(doc["engines"][group] == plan["engines"][group], "engine mismatch")
        limit = (3 if plan["dry"] else 176) if key in (ROGUE, FROST, ENH) else 2
        selected = manifest[key][:limit]
        row = read(folder / (key + ".json"))
        if key in WINDOWS:
            require(
                all("decision_windows" in arm for arm in row["arms"].values()),
                "missing diagnostic intervals",
            )
        require(len(selected) == row["rows"], "diagnostic coverage")
        refs = frozen[key]
        names = {"inherited": refs.get("previous.head"), "v2": refs["v2.head"]}
        if "proposal.head" in refs:
            names["proposal"] = refs["proposal.head"]
        require(
            row["models"]
            == {k: {"base": refs["v1.rly"], "head": v} for k, v in names.items()},
            "wrong actor in probe",
        )
        with np.load(folder / (key + ".npz"), allow_pickle=False) as f:
            require(
                f["profile"].tolist() == [r["id"] for r in selected]
                and f["hero"].tolist() == [r["hero"] for r in selected],
                "unexpected profiles",
            )
            require(
                f["seed"].tolist()
                == [30_833_000_001 + 10 * (1000 * i + j) for j in range(len(selected))],
                "unexpected seeds",
            )
            arms = f["arms"].tolist()
            require(set(arms) == set(names) | {"teacher"}, "arm coverage")
            matches = {}
            for arm, weight in names.items():
                j = arms.index(arm)
                prior = matches.setdefault(weight, j)
                if prior != j:
                    require(
                        np.array_equal(f["scores"][:, 1 + j], f["scores"][:, 1 + prior])
                        and np.array_equal(f["counters"][j], f["counters"][prior])
                        and row["arms"][arm] == row["arms"][arms[prior]],
                        "same head diverged",
                    )
                obs = row["arms"][arm]["observations"]
                require(
                    0 <= obs["casts_to_secondary"] <= obs["casts_with_enemy"]
                    and obs["casts_with_enemy"] + obs["explicit_target_actions"]
                    <= obs["free"],
                    "target counts overlap",
                )
    return doc


def window_report(specs):
    """Display denominators alongside each interval statistic."""
    labels = {
        ROGUE: (
            ("garrote_main", "主目标绞喉"),
            ("garrote_secondary", "副目标绞喉"),
            ("rupture_main", "主目标割裂"),
            ("rupture_secondary", "副目标割裂"),
        ),
        FROST: (
            ("km_lt2", "杀戮机器，符文不足 2 枚"),
            ("km_ge2", "杀戮机器，符文至少 2 枚"),
            ("km_high", "杀戮机器，符能至少 80%"),
            ("rime", "白霜"),
        ),
        ENH: (
            ("reset_room", "打击重置，漩涡武器未满"),
            ("reset_full", "打击重置，漩涡武器已满"),
            ("mw_full", "漩涡武器已满"),
            ("tempest", "Tempest"),
        ),
    }
    rows = [
        "",
        "## 持续效果刷新和被动触发后的反应",
        "",
        "以下统计只使用封存后的训练人物回放。各组选择和决策时点不同，分母可能不同。"
        "同一次触发链可能同时计入多个条件。每个区间内至少发生一次记为一件，不能直接换算为伤害损失。",
        "",
        "### 刺杀潜行者",
        "",
        "以实际施法目标在施法前的流血状态分类。提前刷新可能为了更高倍率的快照。",
        "",
        "| 技能与目标 | 策略 | 施放 | 新挂 | 窗口内刷新 | 提前刷新 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for spec in (ROGUE, FROST, ENH):
        if spec not in specs:
            continue
        if spec == FROST:
            rows.extend(
                [
                    "",
                    "### 冰霜死亡骑士",
                    "",
                    "只计上个决策后新触发、尚未消耗且当前仍生效的杀戮机器或白霜。"
                    "统计从这次选招到下次自由决策之间是否消耗该增益、再次满层触发或消耗符能。"
                    "每场最后一个决策没有后续观测，排除出分母。",
                    "",
                    "| 当前状态 | 策略 | 区间数 | 消耗增益 | 满层溢出 | 消耗符能 | 选择等待 |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
        if spec == ENH:
            rows.extend(
                [
                    "",
                    "### 增强萨满祭司",
                    "",
                    "打击重置仅计实际发生重置且到选招时技能仍就绪的区间。"
                    "前三组统计漩涡武器消耗、溢出和获得。末组单独统计新触发且仍生效的 Tempest 消耗和溢出，末列为漩涡武器消耗。"
                    "所有事件均截止到下次自由决策，每场末帧排除。",
                    "",
                    "| 当前状态 | 策略 | 区间数 | 消耗 | 溢出 | 选择等待 | 获得或末组消耗 |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
        for key, title in labels[spec]:
            for arm, role in LABELS.items():
                if arm not in specs[spec]["arms"]:
                    continue
                s = specs[spec]["arms"][arm]["decision_windows"][key]
                names = (
                    ("new", "refresh", "before")
                    if spec == ROGUE
                    else ("spent", "overflow", "power_spent", "wait")
                    if spec == FROST
                    else (
                        "spent",
                        "overflow",
                        "wait",
                        "mw_spent" if key == "tempest" else "gained",
                    )
                )
                values = [
                    str(s[name])
                    if spec == ROGUE
                    else (f"{s[name] / s['n']:.1%}" if s["n"] else "—")
                    for name in names
                ]
                rows.append(
                    "| " + " | ".join((title, role, str(s["n"]), *values)) + " |"
                )
    return rows


def render(folder):
    report = verify(folder)
    specs = report["specs"]
    n = sum(s["rows"] for s in specs.values())
    lines = [
        "# Relay · 专精机制诊断",
        "",
        (
            f"共核对 **{len(specs)} 个专精、{n} 份训练配置**。每份配置使用一个独立诊断种子，模拟 {report['seconds']} 秒。"
            "旧引擎原生结果与新引擎原版策略的伤害逐场相同。开启和关闭扩展观测时，原版动作、目标、合法掩码与基础输入也逐帧相同。"
        ),
        "",
        (
            "只用训练人物。场景从单体、五目标和两种增援中轮换抽取，固定 50 毫秒延迟，关闭指定嗜血。"
            "每个策略的触发次数会随动作和等待改变。这些对照用于查找行为差异，无法单独证明某项机制导致伤害变化。"
        ),
    ]
    if report.get("build") == "pre-fix":
        lines[2:2] = [
            (
                "本报告对应冻结的开发版引擎。后续吞噬恶魔猎手查询修复另行验证。"
                "三组主进程的哈希见 [loaded-engines.json](loaded-engines.json)，"
                "敏锐潜行者的两份训练锚点用同一套冻结副本单独复核。"
            ),
            "",
        ]

    def section(spec, title, columns, rows):
        if spec not in specs:
            return
        data = specs[spec]
        lines.extend(
            [
                "",
                f"## {title} · {data['rows']} 份配置",
                "",
                "| 策略 | " + " | ".join(columns) + " |",
                "| --- " + "| ---: " * len(columns) + "|",
            ]
        )
        for name, label in LABELS.items():
            if name in data["arms"]:
                arm = data["arms"][name]
                cells = rows(arm, arm["totals"], arm["observations"], arm["rates"])
                lines.append(
                    "| " + label + " | " + " | ".join(str(v) for v in cells) + " |"
                )

    def ratio(value):
        return f"{value:.2%}" if value is not None else "—"

    legacy = (
        (
            ROGUE,
            "致命毒药",
            "legacy_deadly_nonzero",
            "deadly_target_frames",
            "target_frames",
            "目标帧",
        ),
        (
            FROST,
            "符文恢复",
            "legacy_rune_regen_nonzero",
            "recovering_frames",
            "frames",
            "决策",
        ),
        (
            ENH,
            "漩涡武器",
            "legacy_maelstrom_nonzero",
            "mw_positive_frames",
            "frames",
            "决策",
        ),
    )
    if any(key in specs for key, *_ in legacy):
        lines.extend(
            [
                "",
                "## 原版策略可见的状态",
                "",
                "| 机制 | 采样单位 | 总量 | 旧字段非零 | 新字段非零 |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for key, label, old, new, denominator, unit in legacy:
            if key not in specs:
                continue
            row = specs[key]["arms"]["teacher"]
            count = int(row["totals"][denominator])
            observations = row["observations"]
            lines.append(
                f"| {label} | {unit} | {count} | {observations.get(old, 0)} | {observations.get(new, 0)} |"
            )
        lines.extend(
            [
                "",
                "符文一行统计尚有符文正在恢复的决策点，漩涡武器一行以通用漩涡资源作旧字段对照。旧输入中的增益层数仍原样保留。",
            ]
        )

    section(
        ROGUE,
        "刺杀潜行者",
        [
            "战前上毒",
            "装载双毒",
            "首末段均触发",
            "三段均触发",
            "致命命中",
            "增效命中",
            "增效消耗层数",
            "双毒覆盖",
        ],
        lambda a, t, o, r: [
            a["poison_windows"]["precombat_applied"],
            a["poison_windows"]["deadly_and_amplifying"],
            a["poison_windows"]["both_in_first_and_last_thirds"],
            o.get("both_poisons_each_third", "—"),
            int(t["deadly_hits"]),
            int(t["amplifying_hits"]),
            int(t["amplifying_spent"]),
            ratio(r["paired_poison_target_share"]),
        ],
    )
    if ROGUE in specs:
        lines.extend(
            [
                "",
                (
                    "双毒指致命和增效。首末段按首次与末次触发时间核对。三段均触发要求每段内都观测到两种毒药的新命中，跨段的决策间隔不参与。"
                    "覆盖按自由决策时的存活目标计数，不能作为秒数占比。"
                    "绞喉与割裂的首次施放、可刷新期内和提前刷新次数见该专精 JSON 的 observations。"
                ),
            ]
        )
    section(
        FROST,
        "冰霜死亡骑士",
        [
            "恢复中帧数",
            "符文回填",
            "其中直接恢复",
            "直接恢复溢出",
            "杀戮机器消耗",
            "满层浪费",
            "白霜消耗",
            "满层浪费",
        ],
        lambda a, t, o, r: [
            o.get("recovering_frames", 0),
            int(t["runes_filled"]),
            int(t["runes_granted"]),
            int(t["runes_overflow"]),
            int(t["km_spent"]),
            ratio(r["km_overflow_share"]),
            int(t["rime_spent"]),
            ratio(r["rime_overflow_share"]),
        ],
    )
    section(
        ENH,
        "增强萨满祭司",
        [
            "获得层数",
            "消耗层数",
            "溢出层数",
            "溢出率",
            "有效重置",
            "打击冷却缩短（秒）",
            "熔岩猛击冷却缩短（秒）",
            "Hot Hand 触发",
        ],
        lambda a, t, o, r: [
            int(t["mw_gained"]),
            int(t["mw_spent"]),
            int(t["mw_overflow"]),
            ratio(r["mw_overflow_share"]),
            int(t["strike_resets"]),
            round(t["strike_cdr"], 1),
            round(t["lash_cdr"], 1),
            int(t["hot_hand_procs"]),
        ],
    )
    if "test_lock" in report:
        lines.extend(
            [
                "",
                "## 目标选择与切换",
                "",
                "只统计可自由决策的时刻。副目标施法只在有当前主目标、行动实际选中另一个敌人时记录。"
                "执行切换主目标的动作单列。相同权重共用回放。",
                "",
                "| 专精 | 策略 | 决策 | 指向敌人 | 副目标施法 | 切主目标 |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for key in (ROGUE, FROST, ENH):
            if key not in specs:
                continue
            for label, title in LABELS.items():
                if label not in specs[key]["arms"]:
                    continue
                obs = specs[key]["arms"][label]["observations"]
                lines.append(
                    f"| {key} | {title} | {obs['free']} | {obs['casts_with_enemy']} | "
                    f"{obs['casts_to_secondary']} | {obs['explicit_target_actions']} |"
                )
        if all(
            "decision_windows" in r["arms"]["teacher"]
            for key, r in specs.items()
            if key in WINDOWS
        ):
            lines.extend(window_report(specs))
    lines.extend(
        [
            "",
            "## 逐专精复核",
            "",
            (
                "下表均为原版自由决策。目标帧按每个决策点存活的目标数累加。"
                "持续效果和可刷新数只统计该专精跟踪的效果。"
            ),
            "",
            "| 专精 | 配置 | 决策 | 目标帧 | 增援目标帧 | 持续效果 | 可刷新 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for spec, record in specs.items():
        t = record["arms"]["teacher"]["totals"]
        cells = [
            record["rows"],
            *(
                int(t[k])
                for k in (
                    "frames",
                    "target_frames",
                    "add_frames",
                    "active_dots",
                    "refreshable_dots",
                )
            ),
        ]
        lines.append(f"| [{spec}]({spec}.json) | " + " | ".join(map(str, cells)) + " |")
    lines.extend(
        [
            "",
            (
                "各专精同名 NPZ 保存逐场种子、人物标识、原版与策略得分和 64 项原始计数。"
                "汇总文件为 [summary.json](summary.json)，其中包含训练清单、引擎与证据的 SHA-256。"
            ),
            "",
        ]
    )
    path = folder / "report.md"
    path.write_text("\n".join(lines))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(render(p.parse_args().folder))
