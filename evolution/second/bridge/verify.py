"""Fail closed on missing bridge QA, mismatched binaries or stale source hashes."""

import subprocess

from .build import REF, ROOT
from .engine import DEST, atomic, check, digest, dtype, read, save
from .parity import OUTPUT, PANEL


def overview(targets, scenes, observer):
    totals, fixtures = targets["totals"], targets["details"]
    probes = [r["probe"] for r in fixtures if "probe" in r]
    extra = next(p for p in probes if "explicit_switches" in p)
    gate = scenes["secondary_only"]
    direct = len({r["key"] for r in fixtures if r["teacher_direct"]})
    observed = sum("native_events" in r for r in fixtures)
    fixture = observer["fixture"]
    lines = [
        "# Relay 第三轮仿真桥核验",
        "",
        (
            f"覆盖 {totals['specs']} 个专精的 {totals['fixtures']} 个训练锚点。"
            "全部使用独立诊断种子，未将这些战斗送入训练或选模。"
        ),
        "",
        (
            f"- 原生与教师得分逐场相同。{totals['teacher_steps']:,} 次教师选择中，"
            f"{direct} 个专精共有 {totals['teacher_direct']} 次直接指向副目标的动作。"
            "统计依据为技能实例实际指向的敌人，包含影遁等不造成直接伤害的动作，单独切换主目标另计。"
        ),
        (
            f"- 另取 {observed} 个通用桥训练锚点回放旧版原生目标日志，"
            f"{totals['native_event_direct']} 次副目标记录按技能与新标签计数一致。"
        ),
        (
            f"- DAgger 查询 {totals['queries']} 次，得到 {totals['labels']} 对有效标签，"
            f"其中 {totals['dagger_direct']} 对指向副目标。查询前后的策略轨迹、得分和机制计数逐项相同。"
        ),
        f"- 旧先验和旧残差模型共 {totals['legacy_steps']:,} 步，在两代引擎的旧字段和得分上逐项相同。",
        "",
        "## 记录与查询隔离",
        "",
        (
            f"另测吞噬恶魔猎手的 {observer['paired_summaries']} 个训练配置。"
            "两代引擎加载同一旧先验和旧残差头后，常规摘要的得分和决策数逐场相同。"
        ),
        "",
        (
            f"train_017 的诊断种子为 {fixture['seed']}。"
            f"旧版 learn 为 {fixture['legacy_learn']:.6f}，旧版 DAgger 为 {fixture['legacy_dagger']:.6f}。"
            "分别控制轨迹文件的打开与线程目录的遍历后，确认这两处堆分配会影响这场模拟。"
            "现改用栈缓冲区和直接系统调用，保留原生战斗代码。"
            f"修复后的 learn、full_learn 和三档查询都与旧版常规摘要一致，"
            f"得分 {fixture['summary_and_learn']:.6f}，共 {fixture['decisions']} 次决策。"
            f"查询前后 {fixture['free_decisions']} 个可选决策的 "
            f"{len(fixture['equal_fields'])} 个非标签字段完全相同，纯推理没有教师查询或标签。"
        ),
        "",
        (
            f"本例两代引擎的原生路径和当前教师得分均为 {fixture['native_and_teacher']:.6f}。"
            "核验记录见 verification.json 的 observer 字段。"
        ),
        "",
        "## 实际施法与目标切换",
        "",
        (
            "使用临时测试权重提高指定技能和副目标的优先级。"
            "表中刷新次数只统计下一次可选决策已观察到持续伤害剩余时间上升的情况，"
            "未观察到上升的记录无法据此判断是否命中。"
        ),
        "",
        "| 技能 | 直接指定副目标 | 下一步观察到刷新 | 联合对数概率最大绝对误差 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for p in probes:
        lines.append(
            f"| {p['mark']} | {p['direct_casts']} | {p['followup_dot_increases']} | "
            f"{p['max_joint_logp_error']:.3g} |"
        )
    lines.extend(
        [
            "",
            (
                f"另测 {extra['explicit_switches']} 次显式切换主目标，增援离场后主目标恢复。"
                f"改变尚未出现的第二波增援，前 {extra['unchanged_prefix_steps']} 步逐字段相同。"
            ),
            "",
            (
                f"轮回之触诊断种子为 {gate['seed']}。教师在 {gate['teacher']['seconds']:.3f} 秒、"
                f"测试模型在 {gate['actor']['seconds']:.3f} 秒时都只能对副目标出手。"
                "两次均保留主目标槽 0，并向槽 1 施法。"
            ),
            "",
            (
                "检查结果仅说明这些配置下的执行与记录一致。副目标选择受专精和技能清单约束，"
                "测试权重仅用于验证，不能据此推断训练收益。"
            ),
            "",
        ]
    )
    atomic(OUTPUT / "checks.md", "\n".join(lines).encode())


def run():
    roster = read(PANEL / "roster.json")["specs"]
    rows = []
    binaries = {}
    for g in REF:
        exe = DEST / f"simc-{g}"
        receipt = read(DEST / g / "receipt.json")
        check(digest(exe) == receipt["binary"], "binary changed " + g)
        for path, sha in receipt["files"].items():
            check(digest(ROOT / path) == sha, "stale build file " + path)
        meta = subprocess.check_output(["readelf", "-l", "-n", exe], text=True)
        check("INTERP" not in meta and "x86-64-baseline" in meta, "unexpected loader or ISA " + g)
        binaries[g] = receipt["binary"]
        batch = read(OUTPUT / f"{g}.json")
        expected = {(k, h) for k, r in roster.items() if r["group"] == g for h in range(2)}
        check(
            len(batch) == len(expected) and {(r["key"], r["h"]) for r in batch} == expected,
            "missing fixture " + g,
        )
        for r in batch:
            check(
                "error" not in r
                and all(
                    r[k]
                    for k in (
                        "reference",
                        "teacher_same",
                        "teacher_extension_same",
                        "prefix_same",
                        "actor_same",
                    )
                ),
                str(r),
            )
            check(
                r["takeover_seeds"] == [r["seed"] + 2 * i + 1 for i in range(r["count"])],
                "overlapping seed",
            )
            check(0 < r["labels"] <= r["queries"] <= 8 * r["count"], "expert coverage " + r["key"])
            check(r["h"] or not any(r["potion"]), "potion suppression " + r["key"])
        rows.extend(batch)
    scenes = read(OUTPUT / "scenarios.json")
    warmup = read(OUTPUT / "warmup.json")
    check(scenes["binary"] == warmup["binary"] == binaries["core"], "stale scenarios")
    for role in ("teacher", "actor"):
        gate = scenes["secondary_only"][role]
        check(
            not (gate["mask"] & (1 << gate["primary"])) and gate["mask"] & (1 << gate["cast"]),
            "invalid primary execute",
        )
    check(all(r["stride"] == 2 and r["prefix_equal"] for r in warmup["rows"]), "warmup")
    check(
        scenes["potion_True"]["potion_used"] == [1, 1]
        and scenes["potion_False"]["potion_used"] == [0, 0],
        "potion",
    )
    scores = read(OUTPUT / "scoring.json")
    check(
        len(scores) == 2 * len(REF)
        and {(r["group"], bool(r["waves"])) for r in scores}
        == {(g, w) for g in REF for w in (False, True)},
        "missing score checks",
    )
    for r in scores:
        check(
            r["binary"] == binaries[r["group"]]
            and r["pairs"] == 8
            and 0 <= r["max_damage_delta"] < 1e-4
            and 0 <= r["max_dps_delta"] < 1e-5,
            "stale or mismatched scores",
        )
    targets = read(OUTPUT / "targets.json")
    counts = targets["totals"]
    fixtures = targets["details"]
    check(
        targets["current"] == binaries
        and targets["split"] == "train"
        and len(fixtures) == counts["fixtures"] == len(roster) * 2
        and {(r["key"], r["hero"]) for r in fixtures} == {(k, h) for k in roster for h in range(2)}
        and counts["teacher_direct"] > 0
        and counts["dagger_direct"] > 0
        and counts["native_event_direct"] > 0
        and counts["legacy_steps"] > 0
        and all(r["teacher_equal"] and r["legacy_equal"] and r["dagger_isolated"] for r in fixtures),
        "stale target or compatibility audit",
    )
    probes = [r["probe"] for r in fixtures if "probe" in r]
    observer = read(OUTPUT / "observer.json")
    fixture = observer["fixture"]
    summaries = observer["summaries"]
    check(
        observer["binary"] == binaries["core"]
        and observer["previous"] == targets["previous"]["core"]
        and observer["split"] == "train"
        and observer["spec"] == "demon_hunter_devourer"
        and observer["paired_summaries"] == len(summaries) == 80
        and {s["profile"] for s in summaries} == {f"train_{i:03d}" for i in range(80)}
        and fixture["seed"] == 30_870_009_489
        and fixture["unlabelled"]
        and set(fixture["equal_fields"]) == set(dtype(440).names) - {"label", "label_cast"}
        and 0 < fixture["free_decisions"] <= fixture["decisions"]
        and any(
            s["profile"] == "train_017"
            and s["seed"] == fixture["seed"]
            and s["dps"] == fixture["summary_and_learn"]
            and s["decisions"] == fixture["decisions"]
            for s in summaries
        )
        and set(fixture["queries"]) == {"6", "8", "12"}
        and all(
            0 < row["labels"] <= row["queries"] <= int(q) and row["dps"] == fixture["summary_and_learn"]
            for q, row in fixture["queries"].items()
        ),
        "stale or incomplete recording isolation regression",
    )
    check(
        len(probes) == counts["probes"] == 5
        and all(
            p["direct_casts"] > 0
            and p["followup_dot_increases"] > 0
            and p["max_joint_logp_error"] < 2e-5
            and p["dagger_isolated"]
            for p in probes
        )
        and any(
            p.get("explicit_switches", 0) >= 2 and p.get("unchanged_prefix_steps", 0) for p in probes
        ),
        "missing real cast or explicit switch evidence",
    )
    out = {
        "verified_summary_pairs": sum(r["pairs"] for r in scores),
        "max_damage_delta": max(r["max_damage_delta"] for r in scores),
        "max_dps_delta": max(r["max_dps_delta"] for r in scores),
        "binaries": binaries,
        "specs": len(roster),
        "fixtures": len(rows),
        "static_baseline_x86_64": True,
        "verified_native": True,
        "verified_prefix": True,
        "verified_expert_isolation": True,
        "verified_probe_isolation": True,
        "verified_legacy_summaries": observer["paired_summaries"],
        "observer": observer,
        "observer_sha256": digest(OUTPUT / "observer.json"),
        "verified_targets": counts,
        "stride": 2,
        "synthetic_fixture_specs": sorted(
            {r["key"] for r in rows if r["actor_fixture"] == "synthetic"}
        ),
        "totals": {
            name: sum(r[name] for r in rows)
            for name in ("count", "teacher_steps", "full_steps", "actor_steps", "queries", "labels")
        },
        "audits": {
            k: digest(OUTPUT / f"{k}.json")
            for k in [*REF, "scenarios", "warmup", "scoring", "targets"]
        },
    }
    overview(targets, scenes, observer)
    save(OUTPUT / "verification.json", out)
    print(out)
    print("SHA256", digest(OUTPUT / "verification.json"))


if __name__ == "__main__":
    run()
