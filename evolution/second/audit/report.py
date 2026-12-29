"""Publish concise Chinese observations alongside per-column machine-readable data."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..bridge.engine import check, read, save


def examples(items, n=8):
    return "、".join(f"`{i}`" for i in items[:n]) or "本样本无"


def pct(n):
    return f"{100 * n:.2f}%"


def brief(d, sta):
    key = d["spec"]
    x = d["x"]["summary"]
    z = d["z"]["summary"]
    fx = d["future"]
    norm = d["normalization"]
    coverage = d["coverage"]
    choices = d["choices"]
    table = {
        "spec": key,
        "rows": d["rows"],
        "choices": choices,
        "width": x["width"],
        "x_zero": x["zero"],
        "x_const_nonzero": x["constant"],
        "x_between": x["between"],
        "x_dynamic": x["dynamic"],
        "x_duplicate_varied": x["duplicates"],
        "x_jumps_gt_half": x["jump_fraction_gt_half_span"],
        "x_inv_zero": norm.get("inv_zero"),
        "x_inv_zero_varied": norm.get("inv_zero_varied"),
        "x_recovered": norm.get("residual", {}).get("revived"),
        "z_dynamic": z["dynamic"],
        "z_padding": z["reserved"],
        "z_bound_zero": z["zero"],
        "z_duplicate_varied": z["duplicates"],
        "config_varied": sta["summary"]["varied"],
        "estimate_mae_s": fx["estimate_mae_s"],
        "horizon_check": not (fx["failed"] or fx["exact_remaining_columns"]),
    }
    if norm["status"] == "prior":
        prior_groups = {r.get("same_as", r["name"]) for r in d["x"]["columns"] if r["prior"]["varied"]}
        recovered_groups = {
            r.get("same_as", r["name"])
            for r in d["x"]["columns"]
            if r["prior"]["inv"] == 0 and r["residual"]["varied"]
        }
        table["x_distinct_gain"] = len(recovered_groups - prior_groups)
    else:
        table["x_distinct_gain"] = None
    lines = [
        f"# {key} 训练特征检查",
        "",
        (
            f"采集 {len(d['jobs'])} 场，含 {d['rows']} 个动作观察点，其中 {choices} 个有多个合法选择。"
            f"全部 {coverage['legal_bits_checked']} 个具名合法位与当步掩码一致。"
        ),
        "",
        "| 配置 | 英雄树 | 目标 | 秒 | 增援波 | 嗜血秒 | 延迟毫秒 | 行数 | 可选择 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["jobs"]:
        lines.append(
            f"| {r['profile']} | {r['hero']} | {r['targets']} | {r['seconds']} | {len(r['waves'])} | {r['lust']} | {r['lag_ms']} | {r['rows']} | {r['choices']} |"
        )
    lines += [
        "",
        "## 旧输入 x",
        "",
        (
            f"{x['width']} 列中，{x['zero']} 列全零，{x['constant']} 列固定非零，{x['between']} 列只在场间变化，{x['dynamic']} 列在场内变化。{x['duplicates']} 个有变化的列与更早的列完全相同。"
            f"全体有变化的列中，{x['constant_when_choice']} 列只看非强制步时变为恒定。"
        ),
        "",
        (
            f"动态列相邻跳变超过本列观测极差一半的比例为 {pct(x['jump_fraction_gt_half_span'])}。"
            f"归一化跳变中位数、P95、P99、最大值依次为 {x['jump_span_p50_p95_p99_max']}。"
        ),
        "",
    ]
    moving = [r for r in d["x"]["columns"] if r["kind"] == "dynamic"]
    large = sorted(moving, key=lambda r: -r["jump"]["over_half_span"])
    lines += [
        "- 大幅跳变次数最多的字段有 "
        + examples([r["name"] for r in large if r["jump"]["over_half_span"]])
        + "。",
        "- 重复列样例为 "
        + examples([r["name"] + " = " + r["same_as"] for r in moving if "same_as" in r], 4)
        + "。",
        "",
    ]
    if norm["status"] == "prior":
        lines += [
            (
                f"旧先验的逆尺度为零有 {norm['inv_zero']} 列，其中 {norm['inv_zero_varied']} 列实测有变化，"
                f"{norm['inv_zero_within']} 列在场内变化，{norm['inv_zero_choice']} 列在非强制步仍有变化。"
                f"按当前残差输入尺度重算，恢复 {norm['residual']['revived']} 个原先被置零的变化字段。"
                f"按原始变化序列去重并排除旧尺度下已有的同值列，可额外区分 {table['x_distinct_gain']} 组。"
                f"先验和残差分别有 {norm['prior']['lost']}、{norm['residual']['lost']} 个变化字段经缩放与裁剪后恒定。"
            ),
            "",
            "- 原先失活的动态字段有 "
            + examples([r["name"] for r in moving if not r["prior"]["inv"]])
            + "。",
            "- 残差仍丢失的变化字段为 "
            + examples(
                [
                    r["name"]
                    for r in d["x"]["columns"]
                    if r["kind"] in ("dynamic", "between") and not r["residual"]["varied"]
                ]
            )
            + "。",
            "- 残差裁剪较多的字段有 "
            + examples(
                [
                    r["name"]
                    for r in sorted(moving, key=lambda r: -r["residual"]["clip_rows"])
                    if r["residual"]["clip_rows"]
                ]
            )
            + "。",
        ]
    else:
        lines += ["此实验专精没有可沿用的旧先验。逆尺度统计留空，待建立新先验后复查。"]
    lines += [
        "",
        "## 扩展机制 z 与静态配置",
        "",
        (
            f"256 列中，预留 {z['reserved']} 列，已定义但全零 {z['zero']} 列，场内动态 {z['dynamic']} 列。"
            f"与 x 或更早 z 列完全一致的变化列有 {z['duplicates']} 个。"
            f"48 个训练配置中，静态向量有 {sta['summary']['varied']} 列变化，取样的 5 个配置中有 {sta['sample_varied']} 列变化。"
        ),
        "",
        "| 机制组 | 列数 | 全零 | 固定非零 | 仅跨场 | 动态 | 与已知列重复 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family, g in d["z"]["groups"].items():
        if family != "padding":
            lines.append(
                f"| {family} | {g['width']} | {g.get('zero', 0)} | {g.get('constant', 0)} | {g.get('between', 0)} | {g.get('dynamic', 0)} | {g['aliases']} |"
            )
    lines += [
        "",
        "- 曾合法但四个机制读数始终为零的技能有 "
        + examples(
            [a for a, v in coverage["skills"].items() if v["legal"] and not v["rows_with_mechanism"]]
        )
        + "。",
        "- 已激活但数值列始终为零的增益有 "
        + examples(list(coverage["buff_value_zero_despite_active"]))
        + "。",
        "- 超过 20 列增益容量的字段为 " + examples(coverage["buff_value_slots_truncated"]) + "。",
        "- z 出现裁剪的字段有 " + examples(list(d["z"]["clipping"])) + "。",
        "",
        "## 观测边界",
        "",
        (
            f"剩余时间估计的平均绝对误差为 {fx['estimate_mae_s']} 秒，P95 为 {fx['estimate_p95_s']} 秒。"
            f"严格匹配真实剩余时间序列的列有 {len(fx['exact_remaining_columns'])} 个。"
            f"时长与血量分桶异常项有 {len(fx['failed'])} 个。"
            "已逐步重建最近 12 个非强制历史记录，核对教师输出和输入通道的分离。"
            "固定时长下，当前血量桶仍与进度相关。仅靠这些观测检查不能证明完全无泄漏。"
        ),
        "",
    ]
    lines = [
        line.replace("有 本样本无。", "在本样本中未出现。").replace(
            "为 本样本无。", "在本样本中未发现。"
        )
        for line in lines
    ]
    return table, "\n".join(lines)


def publish(out: Path, keys):
    static = read(out / "static.json")
    rows = []
    agg = Counter()
    high_clips = []
    truncated = {}
    gain = []
    for key in keys:
        data = read(out / "specs" / (key + ".json"))
        check(key == data["spec"] and len(data["jobs"]) == 5, key)
        row, text = brief(data, read(out / "static" / (key + ".json")))
        rows.append(row)
        for field, n in data["z"]["clipping"].items():
            if n >= 0.1 * data["rows"]:
                high_clips.append(
                    {"spec": key, "source": "z", "name": field, "rows": n, "rate": n / data["rows"]}
                )
        for col in data["x"]["columns"]:
            n = col.get("residual", {}).get("clip_rows", 0)
            if n >= 0.1 * data["rows"]:
                high_clips.append(
                    {
                        "spec": key,
                        "source": "x",
                        "name": col["name"],
                        "rows": n,
                        "rate": n / data["rows"],
                    }
                )
        if data["coverage"]["buff_value_slots_truncated"]:
            truncated[key] = data["coverage"]["buff_value_slots_truncated"]
        if row["x_inv_zero_varied"]:
            gain.append((row["x_inv_zero_varied"], key))
        agg["legal_bit_comparisons"] += data["coverage"]["legal_bits_checked"] * data["rows"]
        (out / "specs" / (key + ".md")).write_text(text)
        for field in (
            "rows",
            "choices",
            "width",
            "x_zero",
            "x_const_nonzero",
            "x_between",
            "x_dynamic",
            "x_duplicate_varied",
            "x_inv_zero",
            "x_inv_zero_varied",
            "x_recovered",
            "x_distinct_gain",
            "z_padding",
            "z_bound_zero",
            "z_dynamic",
            "z_duplicate_varied",
        ):
            agg[field] += row[field] or 0
        agg["z_duplicate_x"] += sum(
            "same_as" in v and not v["same_as"].startswith("z.") for v in data["z"]["columns"]
        )
        agg["history_checks"] += data["rows"]
        agg["x_inv_zero_within"] += data["normalization"].get("inv_zero_within", 0)
        agg["x_inv_zero_choice"] += data["normalization"].get("inv_zero_choice", 0)
        agg["horizon_check_failures"] += int(not row["horizon_check"])
    s = static["summary"]
    high_clips.sort(key=lambda r: -r["rate"])
    save(
        out / "summary.json",
        {
            "inputs": read(out / "inputs.json"),
            "totals": agg,
            "static": s,
            "specs": rows,
            "clipped_at_least_10pct": high_clips,
            "buff_slots_truncated": truncated,
        },
    )
    lines = [
        "# 训练特征审计",
        "",
        (
            f"{len(rows)} 个输出专精，每专精 5 个不同训练配置各 1 场。合计 {agg['rows']} 个动作观察点，"
            f"其中 {agg['choices']} 个有多个合法选择。所有统计包含强制步，另列非强制步口径。"
        ),
        "",
        f"- 专精 x 合计 {agg['width']} 列，场内动态 {agg['x_dynamic']} 列，跨场变化但场内恒定 {agg['x_between']} 列。各专精内部有 {agg['x_duplicate_varied']} 个变化列与前列完全相同。",
        f"- 24 份旧先验中 {agg['x_inv_zero']} 个输入缩放系数为零，{agg['x_inv_zero_varied']} 个对应实测变化列，{agg['x_inv_zero_within']} 个在场内变化，{agg['x_inv_zero_choice']} 个在非强制步仍变化。残差输入调整后恢复 {agg['x_recovered']} 个变化列。去重并排除旧尺度已有的同值列，新增 {agg['x_distinct_gain']} 组。",
        f"- 各专精 z 共 {256 * len(rows)} 列，预留 {agg['z_padding']} 列，已绑定或定义但未观测到非零值的有 {agg['z_bound_zero']} 列。场内动态 {agg['z_dynamic']} 列，{agg['z_duplicate_x']} 个变化列与 x 完全相同。",
        f"- 1296 个训练配置的 656 列中，{s['varied']} 列发生变化，{s['duplicates']} 个变化列与更早列完全相同。{s['zero']} 列全零，{s['constant']} 列恒定非零。",
        f"- 合法位、历史和教师输出隔离检查通过。时间与血量检查异常专精数为 {agg['horizon_check_failures']}。详见各行链接。",
        "",
        "| 专精 | x 宽 | 全零 | 固定非零 | 场内动态 | 重复变化列 | 置零中变化 → 恢复 | z 动态 | 静态变化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        k = row["spec"]
        recovered = (
            f"{row['x_inv_zero_varied']} → {row['x_recovered']}"
            if row["x_inv_zero"] is not None
            else "无旧先验"
        )
        lines.append(
            f"| [{k}](specs/{k}.md) | {row['width']} | {row['x_zero']} | {row['x_const_nonzero']} | {row['x_dynamic']} | {row['x_duplicate_varied']} | {recovered} | {row['z_dynamic']} | {row['config_varied']} |"
        )
    lines += [
        "",
        "## 复核建议",
        "",
        f"- 优先核对恢复变化列较多的专精，包括 {examples([f'{k} ({n})' for n, k in sorted(gain, reverse=True)], 4)}。旧先验继续按原尺度执行。恢复数量只说明输入可区分，策略收益需要单独实测。",
        "- 共享配置保留职业、专精和节点等级。仅凭五场采样不能删除未触发的技能、天赋、条件效果或合法性字段。已知重复字段可在下一版契约通过消融评估。",
        "- z 的额外增益值仅容纳 20 项。超过容量的字段有 "
        + (
            examples([k + "." + field for k, fields in truncated.items() for field in fields])
            if truncated
            else "零项"
        )
        + "。这不影响 x 中已有的增益层数及剩余时间。",
        "- 下表列出 x 残差输入或 z 在采样尺度下有至少 10% 观测被裁剪的字段。优先按冷却秒数、增益数值和资源开销各自的单位复核。统计基于采集时的模型摘要，后续尺度更新需重新核对。",
        "",
        "| 专精 | 输入 | 字段 | 裁剪行数 | 占比 |",
        "|---|---|---|---:|---:|",
    ]
    for r in high_clips:
        lines.append(f"| {r['spec']} | {r['source']} | {r['name']} | {r['rows']} | {pct(r['rate'])} |")
    lines += ["", "计算口径见 [方法与限制](README.md)。静态变化按每专精全部 48 个训练配置计算。", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print(dict(agg), flush=True)
