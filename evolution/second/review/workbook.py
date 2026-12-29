"""Create a local, formula-free audit workbook. Every numeric cell is a number."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import xlsxwriter as xw

from .data import GROUPS, REASONS, SOURCES, STAGES, group_name

NAVY = "#12293E"
TEAL = "#007767"
INK = "#20394B"
BLUE = "#30588A"
RUST = "#A74332"
GRAY = "#546E7E"
MIST = "#F1F6F8"
LINE = "#DFEAED"
WHITE = "#FFFFFF"


def yn(v):
    return None if v is None else ("是" if v else "否")


def reasons(c):
    if c["passed"]:
        return "通过"
    return "、".join(REASONS[key] for key in c["reasons"])


def field(obj, *names):
    for key in names:
        if obj is None:
            return None
        obj = obj.get(key)
    return obj


def at(s, key):
    return field(s, "groups", key, "gain")


def series(values):
    return " / ".join(map(str, values))


def lust(t):
    return "关闭覆盖" if t < 0 else "开场" if t == 0 else f"{t} 秒"


def potion(a):
    return "按原配" if a is None else ("允许" if a else "禁用")


def numeric(v, precision=2):
    return "" if v is None else str(round(v, precision))


def ranking(d):
    roster = list(d["specs"].values())
    return sorted(roster, key=lambda r: (r["team"], -r["all"]["gain"]))


def color_for(name):
    return {"独立评估": TEAL, "训练": BLUE, "方法": GRAY, "诊断": "#87508B"}.get(
        name, NAVY
    )


class Book:
    def __init__(self, path, data):
        self.d = data
        self.is_dry = data["proof"]["dry"]
        self.book = xw.Workbook(
            str(path),
            {
                "strings_to_urls": False,
                "strings_to_formulas": False,
                "strings_to_numbers": False,
                "use_zip64": True,
            },
        )
        self.book.set_properties(
            {
                "title": "Relay 2 · 自适应 APL 实验工作簿",
                "author": "Relay 研究记录",
                "comments": "该工作簿记录冻结策略的离线实验与训练过程。",
            }
        )
        self.base = {
            "font_name": "Microsoft YaHei",
            "font_size": 10,
            "font_color": INK,
            "valign": "vcenter",
        }
        self.formats = {}
        self.index = self.book.add_worksheet("阅读指南")
        self.title_style = self.style(
            bold=True, font_size=15, bg_color=NAVY, font_color=WHITE, indent=1
        )
        self.note_style = self.style(
            font_size=10, bg_color=MIST, font_color=GRAY, indent=1
        )
        self.pages = []

    def style(self, **kwargs):
        return self.book.add_format({**self.base, **kwargs})

    def value_style(self, kind, odd):
        k = (kind, odd)
        if k in self.formats:
            return self.formats[k]
        spec = {"bottom": 1, "bottom_color": LINE, "bg_color": MIST if odd else WHITE}
        if kind in ("name", "key", "str", "note"):
            spec.update(align="left", indent=1)
            if kind == "name":
                spec.update(bold=True, font_color=NAVY)
            if kind == "key":
                spec.update(font_name="Consolas", font_size=9, font_color=GRAY)
            if kind == "note":
                spec.update(text_wrap=True, font_size=9)
        else:
            spec.update(
                align="right",
                indent=1,
                num_format={
                    "pct": "0.00%;[Red]\\-0.00%;0.00%",
                    "gain": '"+ "0.000%;[Red]"- "0.000%;0.000%',
                    "pp": '"+ "0.000;[Red]"- "0.000;0.000',
                    "dec": "#,##0.00",
                    "prec": "0.00000",
                    "int": "#,##0",
                    "seed": "0",
                }[kind],
            )
            if kind in ("gain", "pp"):
                spec["bold"] = True
        self.formats[k] = self.style(**spec)
        return self.formats[k]

    def table(
        self, name, title, desc, headers, rows, freeze=2, category="独立评估", height=22
    ):
        ws = self.book.add_worksheet(name)
        ws.hide_gridlines(2)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.set_paper(8 if len(headers) > 14 else 9)
        ws.repeat_rows(0, 3)
        ws.center_horizontally()
        ws.set_zoom(85)
        ws.set_tab_color(color_for(category))
        ws.set_default_row(height)
        ws.set_row(0, 36)
        ws.set_row(1, 30)
        ws.set_row(2, 7)
        ws.set_row(3, 34)
        ws.set_footer("&LRelay 2    /    " + name + "&R&P  /  &N")
        ws.freeze_panes(4, freeze)
        banner = ("流程演练  ·  " if self.is_dry else "") + title
        ws.merge_range(0, 0, 0, len(headers) - 1, banner, self.title_style)
        ws.merge_range(1, 0, 1, len(headers) - 1, desc, self.note_style)
        head = self.style(
            bold=True,
            bg_color=color_for(category),
            font_color=WHITE,
            text_wrap=True,
            align="left",
            indent=1,
        )
        for i, (key, kind, width) in enumerate(headers):
            ws.set_column(i, i, width)
            ws.write(3, i, key, head)
        if len({a for a, _, _ in headers}) != len(headers):
            raise ValueError("duplicate spreadsheet fields " + name)
        size = 0
        for size, values in enumerate(rows, 1):
            if len(values) != len(headers):
                raise ValueError(
                    f"wrong number of columns {name} {len(values)} {len(headers)}"
                )
            for j, (value, (_, kind, _)) in enumerate(zip(values, headers)):
                style = self.value_style(kind, size % 2 == 0)
                if value is None:
                    ws.write_blank(3 + size, j, None, style)
                else:
                    rc = ws.write(3 + size, j, value, style)
                    if rc:
                        raise ValueError(
                            f"invalid spreadsheet value {name} {size} {j} {rc}"
                        )
        if size:
            ws.autofilter(3, 0, 3 + size, len(headers) - 1)
        self.pages.append((name, category, title, size, desc))

    def guide(self):
        d = self.d
        ws = self.index
        ws.hide_gridlines(2)
        ws.set_tab_color(NAVY)
        ws.set_zoom(90)
        ws.set_portrait()
        ws.set_paper(9)
        ws.fit_to_pages(1, 1)
        ws.set_column(0, 0, 2)
        ws.set_column(1, 1, 22)
        ws.set_column(2, 2, 16)
        ws.set_column(3, 3, 12)
        ws.set_column(4, 4, 90)
        ws.set_row(0, 9)
        ws.set_row(1, 45)
        ws.merge_range(
            "B2:E2",
            ("流程演练  ·  " if self.is_dry else "")
            + "Relay   /   第三代自适应 APL      实验工作簿",
            self.title_style,
        )
        p = d["proof"]
        stamp = datetime.fromtimestamp(d["reported"], UTC).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        ws.set_row(2, 28)
        ws.merge_range(
            "B3:E3",
            f"SimC {d['source']}     /     游戏数据 {d['game']}     /     {stamp}     /     {p['model_count']} 个专精     /     {p['episodes']:,} 场",
            self.note_style,
        )
        wide = self.style(
            align="left", indent=1, text_wrap=True, bottom=1, bottom_color=LINE
        )
        label = self.style(bold=True, bg_color=MIST, font_color=TEAL, indent=1)
        head = self.style(bold=True, bg_color=TEAL, font_color=WHITE, indent=1)
        link = self.style(font_color=TEAL, underline=1, indent=1, bold=True)
        notes = [
            (
                "使用边界",
                "本文件仅供演练。所有配置均来自训练集，不建模正式资格。"
                if self.is_dry
                else "测试覆盖预注册样本。全体角色的所有合法状态未穷尽。增辉用固定五人队总 DPS，单列分析。",
            ),
            (
                "读数",
                "每个场景以策略 DPS 均值除以原版均值再减一。先等权汇总各场景，再比较专精。第一代与提交模型之间的差用原版作共同分母，单位是百分点。",
            ),
            (
                "配对与功效",
                f"每场景须有三批独立配对种子，每批至少 200 对并达到 90% 设计功效。要求平均提升至少 0.5%，三批均为正，单侧配对 t 下界为正。Bonferroni 家族为 {d['gate']} 项。",
            ),
            (
                "区间与退化",
                "95% 描述区间仅衡量给定场景下的种子误差，未做多重校正。P10 是场景增益第 10 百分位。退化率是低于原版的场景占比。空白表示不适用或未测。",
            ),
            (
                "数据分区",
                "从训练集更新权重。用开发集选择唯一候选。主盲测包含各场景的三批配对比较。补充复测单独列出，不能追加进原验收。计分场数不含预热。",
            ),
            (
                "历史权重",
                "一代指基础 MLP。平衡、湮灭和增辉的一代模型来自早期固定起手示范。上轮指上一轮封存权重。本轮开发集决定是否沿用。",
            ),
            ("审计标识", d["protocol"]),
        ]
        row = 4
        for key, text in notes:
            ws.set_row(row, 37)
            ws.write(row, 1, key, label)
            ws.merge_range(row, 2, row, 4, text, wide)
            row += 1
        row += 1
        ws.set_row(row, 26)
        for i, h in enumerate(("跳转工作表", "分区", "记录数", "内容"), 1):
            ws.write(row, i, h, head)
        for name, group, title, n, desc in self.pages:
            row += 1
            ws.set_row(row, 33)
            ws.write_url(row, 1, f"internal:'{name}'!A1", link, name)
            ws.write(row, 2, group, self.value_style("str", row % 2))
            ws.write(row, 3, n, self.value_style("int", row % 2))
            ws.write(row, 4, desc, wide)
        ws.activate()

    def close(self):
        self.guide()
        self.book.close()


def n(label, width=19):
    return (label, "name", width)


def st(label, width=18):
    return (label, "str", width)


def key(label, width=24):
    return (label, "key", width)


def pct(label, width=14):
    return (label, "pct", width)


def g(label, width=15):
    return (label, "gain", width)


def i(label, width=14):
    return (label, "int", width)


def dec(label, width=15):
    return (label, "dec", width)


def pp(label, width=15):
    return (label, "pp", width)


def seed(label):
    return (label, "seed", 19)


def rate(label):
    return (label, "prec", 16)


def delta(value):
    return value * 100 if value is not None else None


def write_roster(book, rs):
    def body():
        pos = 0
        for r in rs:
            a = r["all"]
            if not r["team"]:
                pos += 1
            yield [
                r["name"],
                pos if not r["team"] else None,
                "五人队" if r["team"] else "个人",
                yn(r["experimental"]),
                r["training"]["games"],
                r["games"]["dev"],
                r["games"].get("test", 0),
                r["games"].get("extra", 0),
                a["cells"],
                a["pairs"],
                r["v1"],
                a["gain"],
                delta(r["change"]),
                *a["ci95"],
                a["p10"],
                a["worst"],
                a["drop_rate"],
                a["best"],
                a["median"],
                a["negative"],
                a["formal"],
                a["passed"],
                r["worst"],
                r["generations"],
                r["promotions"],
                SOURCES[r["selection"]],
                yn(r["guard"]),
                r["latency_us"],
                r["model"]["weights"] / 1024,
                r["key"],
                r["model"]["sha"],
            ]

    book.table(
        "专精结果",
        "冻结模型与原版 APL 的配对结果",
        "排名使用每个场景等权的提交模型相对收益。增辉单列。95% 区间只含蒙特卡洛误差，正式结论以场景级门槛为准。",
        [
            n("专精"),
            i("个人排名", 12),
            st("计分", 12),
            st("实验", 10),
            i("训练场数"),
            i("开发场数"),
            i("主盲测场数"),
            i("复测场数"),
            i("主场景数"),
            i("配对数"),
            g("一代 / 原版"),
            g("提交模型 / 原版"),
            pp("提交模型减一代\n百分点"),
            g("95% 下限"),
            g("95% 上限"),
            g("P10"),
            g("最差"),
            pct("退化率"),
            g("最佳"),
            g("中位数"),
            i("退化场景"),
            i("有资格"),
            i("通过数"),
            key("最差 ID", 15),
            i("进化代数"),
            i("采纳次数"),
            st("开发集选择", 26),
            st("建议保留一代", 18),
            dec("提交模型推理 µs"),
            dec("权重 KiB"),
            key("模型键", 31),
            key("模型包 SHA-256", 68),
        ],
        body(),
    )

    def coverage():
        for r in rs:
            b = r["configs"]
            t = r["training"]
            v = b["scenes"]["training"]
            yield [
                r["name"],
                *b["heroes"],
                t["contexts"],
                b["talents"],
                b["equipment"],
                b["level_min"],
                b["level_max"],
                b["ilvl_focus"],
                b["weapons"],
                b["sets"],
                b["effects"],
                b["actions"],
                t["active_contexts"],
                v["signatures"],
                series(v["targets"]),
                min(v["durations"]),
                max(v["durations"]),
                series(v["lags"]),
                v["switches"],
                v["waves"],
                v["lust"].get("off", 0),
                v["lust"].get("start", 0),
                v["lust"].get("later", 0),
                json.dumps(b["provenance"], ensure_ascii=False),
                r["key"],
            ]

    book.table(
        "训练覆盖",
        "生效的角色配置与训练场景",
        "配置用实际生效的节点等级与装备签名计数。场景含训练初选、搜索和复核。接管、增援与嗜血计数按已安排的场景记录，允许重复。",
        [
            n("专精"),
            st("英雄树 A", 26),
            st("英雄树 B", 26),
            i("角色配置"),
            i("天赋签名"),
            i("装备签名"),
            dec("最低装等"),
            dec("最高装等"),
            i("320–340 数"),
            i("武器签名"),
            i("套装签名"),
            i("效果签名"),
            i("动作槽"),
            i("PPO 配置"),
            i("不同场景"),
            st("基础目标数", 22),
            i("最短秒数"),
            i("最长秒数"),
            st("延迟档 ms", 31),
            i("接管记录"),
            i("增援记录"),
            i("嗜血关闭"),
            i("嗜血开场"),
            i("嗜血延迟"),
            st("配置来源", 65),
            key("模型键", 32),
        ],
        coverage(),
        freeze=1,
        category="训练",
    )


def write_generalization(book, rs):
    def rows():
        for r in rs:
            a = r["all"]
            yield [
                r["name"],
                a["gain"],
                at(r, "in_domain"),
                *[at(r, k) for k in GROUPS],
                at(r, "ordinary"),
                at(r, "takeover"),
                r["suffix"],
                at(r, "one"),
                at(r, "waves"),
                at(r, "fixed"),
                *[
                    field(r["groups_by_hero"], hero, "gain")
                    for hero in r["configs"]["heroes"]
                ],
                *r["configs"]["heroes"],
                field(r, "extra", "gain"),
                field(r, "extra", "cells"),
                r["paired_prior"]["changed"],
                r["paired_prior"]["pairs"],
            ]

    book.table(
        "泛化",
        "按未见条件分别衡量泛化能力",
        "各列为提交模型相对原版的均值增益。域内排除低装等，接管后列只看接管后剩余伤害。子组会重叠，不能相加。",
        [
            n("专精"),
            g("全部"),
            g("域内"),
            g("未见天赋"),
            g("未见装备"),
            g("两者未见"),
            g("低装等"),
            g("正常起手"),
            g("接管全程"),
            g("接管后"),
            g("纯单体"),
            g("增援"),
            g("固定目标"),
            g("英雄 A"),
            g("英雄 B"),
            st("英雄树 A", 25),
            st("英雄树 B", 25),
            g("补充复测"),
            i("复测场景"),
            i("提交模型与一代\nDPS 不同对数", 18),
            i("主盲测对数"),
        ],
        rows(),
        freeze=1,
    )

    def cases():
        for r in rs:
            for c in r["cases"]:
                s = c["scene"]
                v = c["dps"]
                prior = c["comparisons"]["v1"]
                yield [
                    r["name"],
                    c["cid"],
                    group_name(c["kind"]),
                    c["hero_name"],
                    c["ilvl"],
                    s["n"],
                    s["seconds"],
                    s["takeover"],
                    field(c, "actual_switch", "mean"),
                    json.dumps(s["waves"], separators=(",", ":")),
                    lust(s["lust"]),
                    potion(s["potion"]),
                    s["lag"],
                    v["native"],
                    v["v1"],
                    v["v2"],
                    c["gains"]["v1"],
                    c["gain"],
                    delta(prior["gain"]),
                    field(c, "metrics", "suffix_gain"),
                    c["pairs"],
                    c["per_batch"],
                    *c["batch_gains"],
                    c["lower_over_base"],
                    c["planned_sd"],
                    c["required_n"],
                    c["power"],
                    yn(c["formal"]),
                    yn(c["passed"]),
                    reasons(c),
                    c["wins"],
                    c["unchanged"],
                    prior["changed"],
                    c["relative_sd"],
                    c["mean_diff"],
                    c["lower_dps"],
                    c["family"],
                    c["critical"],
                    c["provenance"],
                    c["warning_count"],
                    c["uid"],
                ]

    book.table(
        "主盲测",
        "每个预注册场景的收益、控制变量与资格",
        "接管和战斗时长的单位为秒，0 表示正常起手。每个增援条目依次给出出现秒数、持续秒数和新增目标数。资格不足时通过列留空。",
        [
            n("专精"),
            key("配置 ID", 15),
            st("留出组", 23),
            st("英雄树", 26),
            dec("装等"),
            i("基础目标"),
            i("战斗秒数"),
            i("接管切点"),
            dec("实际平均接管"),
            st("增援时间表", 38),
            st("嗜血覆盖", 15),
            st("药水", 13),
            i("延迟 ms"),
            dec("原版 DPS", 17),
            dec("一代 DPS", 17),
            dec("提交模型 DPS", 17),
            g("一代收益"),
            g("提交模型收益"),
            pp("提交模型减一代\n百分点"),
            g("接管后收益"),
            i("配对总数"),
            i("每批配对"),
            g("批次 1"),
            g("批次 2"),
            g("批次 3"),
            g("校正下界"),
            pct("计划相对 SD"),
            i("每批要求"),
            pct("设计功效"),
            st("正式资格", 14),
            st("是否通过", 14),
            st("未通过或证据不足原因", 104),
            i("高于原版"),
            i("等于原版"),
            i("与一代不同"),
            pct("实测相对 SD"),
            dec("DPS 差"),
            dec("DPS 差下界"),
            i("校正项数"),
            rate("单侧 t 临界值"),
            st("装备来源", 25),
            i("探针警告数"),
            key("场景摘要", 19),
        ],
        cases(),
        freeze=2,
    )

    def regs():
        for r in rs:
            for tag, part in (("主盲测", r["cases"]), ("独立复测", r["extras"])):
                store = {c["cid"]: c for c in r["cases"]}
                for c in part:
                    match = store[c["cid"]]
                    yield [
                        r["name"],
                        c["cid"],
                        tag,
                        c["per_batch"],
                        c["stride"],
                        *c["bases"],
                        c["uid"],
                        match["talent_digest"],
                        match["gear_digest"],
                        match["profile_digest"],
                        r["model"]["sha"],
                        r["key"],
                    ]

    book.table(
        "配对种子",
        "检查不同组别的种子和输入身份",
        "每批首个计分种子为基数加 1，其后按步长递增。场景内的各策略使用同一序列。所有摘要列采用 SHA-256，场景摘要取前 14 位。",
        [
            n("专精"),
            key("配置 ID", 15),
            st("评估", 15),
            i("每批配对数"),
            i("步长"),
            seed("首批基数"),
            seed("第二批基数"),
            seed("第三批基数"),
            key("场景摘要", 20),
            *[
                key(nm, 70)
                for nm in ("天赋摘要", "装备摘要", "角色配置摘要", "策略包摘要")
            ],
            key("专精键", 33),
        ],
        regs(),
        category="方法",
    )

    def segments():
        for r in rs:
            for c in r["strata"]:
                yield [
                    r["name"],
                    c["label"],
                    c["cells"],
                    c["pairs"],
                    c["v1"],
                    c["gain"],
                    c["worst"],
                    c["p10"],
                    c["drop_rate"],
                    c["suffix"],
                    *c["ci95"],
                ]

    book.table(
        "作战条件",
        "各个专精在不同战斗条件下的表现",
        "按战斗时长、目标、接管、动态增援和临时增益拆分。同一场景会出现在多个条件下，各子组仅描述相关性。",
        [
            n("专精"),
            st("场景条件"),
            i("场景数"),
            i("配对数"),
            g("一代收益"),
            g("提交模型收益"),
            g("最差"),
            g("P10"),
            pct("退化率"),
            g("仅接管后"),
            g("95% 下限"),
            g("95% 上限"),
        ],
        segments(),
    )
    if any(r["extras"] for r in rs):

        def again():
            for r in rs:
                by = {c["cid"]: c for c in r["cases"]}
                for c in r["extras"]:
                    yield [
                        r["name"],
                        c["cid"],
                        group_name(c["kind"]),
                        by[c["cid"]]["gain"],
                        c["gain"],
                        c["pairs"],
                        *c["batch_gains"],
                        c["dps"]["native"],
                        c["dps"]["v2"],
                        c["lower_over_base"],
                    ]

        book.table(
            "补充复测",
            "相同已封存策略与新配对种子的独立复测",
            "与主盲测使用相同配置，复测只比较原版与提交模型。结果独立列示，不并入主盲测或验收统计。",
            [
                n("专精"),
                key("配置 ID", 15),
                st("留出组", 23),
                g("主盲测收益"),
                g("复测收益"),
                i("新配对数"),
                g("复测批次 1"),
                g("复测批次 2"),
                g("复测批次 3"),
                dec("原版 DPS", 18),
                dec("提交模型 DPS", 18),
                g("校正下界"),
            ],
            again(),
        )


def write_fit(book, rs):
    def counts():
        for r in rs:
            t = r["training"]
            yield [
                r["name"],
                t["games"],
                t["teacher"],
                t["dagger"],
                t["ppo"],
                t["steps"],
                t["active_contexts"],
                r["generations"],
                r["promotions"],
                r["cpu"],
                r["simple_prefix"],
                t["s1_equal"],
                t["s1_total"],
                r["counts"].get("train_warmups"),
                r["games"]["dev"],
                r["games"].get("test"),
                r["games"].get("extra"),
                r["counts"].get("dev_cpu"),
                r["counts"].get("test_cpu"),
                r["winner"],
                r["first_gen"],
            ]

    book.table(
        "训练场次",
        "计分对局与有效训练信号",
        "训练含教师、控制、策略探索、筛选与回归。PPO 对局属于训练场次子集。教师观测与 DAgger 标签按步骤计数。预热单列。",
        [
            n("专精"),
            i("训练场次"),
            i("教师观察步"),
            i("DAgger 标签", 18),
            i("PPO 场次"),
            i("PPO 训练步"),
            i("PPO 配置"),
            i("进化代数"),
            i("采纳次数"),
            dec("训练 CPU 秒"),
            i("训练接管场次"),
            i("起手完全一致组"),
            i("起手对照组"),
            i("训练预热"),
            i("开发场次"),
            i("盲测场次"),
            i("复测场次"),
            dec("开发 CPU 秒"),
            dec("盲测含复测\nCPU 秒"),
            key("封存权重", 24),
            i("首次保留代"),
        ],
        counts(),
        1,
        "训练",
    )

    def timeline():
        for r in rs:
            for a in r["gen"]:
                yield [
                    r["name"],
                    a["generation"],
                    a["elapsed"],
                    a["actor"],
                    a["v1"],
                    a["retained"],
                    a["worst"],
                    a["winner"],
                    a["effect"],
                    a.get("confirmed"),
                    a["pairs"],
                    yn(a["accepted"]) if a["generation"] else None,
                    a.get("reason"),
                    a["rate"],
                    a["radius"],
                    a.get("candidates"),
                    a.get("ppo"),
                    a.get("steps"),
                    a.get("labels"),
                    a.get("kl"),
                    a["time"],
                ]

    book.table(
        "每代记录",
        "每代回归曲线与候选筛选",
        "固定训练集回归面板的收益相对原版。初筛和复核的收益指候选减继任前权重，再除以原版。第 0 代是初始选择。未复核时该列留空。",
        [
            n("专精"),
            i("代数", 10),
            dec("累计秒数"),
            key("当代保留", 25),
            g("固定一代"),
            g("固定提交模型"),
            g("固定最差"),
            key("初筛优胜", 23),
            g("初筛收益"),
            g("复核收益"),
            i("初筛配对数"),
            st("采纳", 10),
            st("复核判断", 32),
            pct("变异率"),
            rate("扰动尺度"),
            i("候选数"),
            i("PPO 场次"),
            i("策略步"),
            i("DAgger 标签", 19),
            rate("KL"),
            dec("本代秒数"),
        ],
        timeline(),
        2,
        "训练",
    )

    def dev():
        for r in rs:
            for case in r["dev_cases"]:
                a = case["gains"]
                yield [
                    r["name"],
                    case["scene"]["cid"],
                    group_name(case["kind"]),
                    a["v1"],
                    a["leader"],
                    a.get("previous"),
                    a["s1"],
                    a["bc"],
                    a["damped"],
                    r["selection"],
                    a[r["selection"]],
                    case["sd"][r["selection"]],
                    r["required"],
                    yn(r["guard"]),
                ]

    book.table(
        "开发验证",
        "仅开发集选择最后提交的权重",
        "每专精用全部开发场景选一个候选。评分为均值加 0.16 倍 P20 和 0.035 倍最差值。均值、评分和 P10 回归检查另给保留一代的建议。",
        [
            n("专精"),
            key("配置 ID", 15),
            st("留出组", 22),
            g("一代"),
            g("进化保留"),
            g("上轮提交"),
            g("起手模仿"),
            g("多配置模仿"),
            g("保守更新"),
            key("选择的候选", 19),
            g("选择后收益"),
            pct("选择后相对 SD", 18),
            i("盲测每批要求"),
            st("建议保留一代", 18),
        ],
        dev(),
        2,
        "训练",
    )


def write_diagnostics(book, rs):
    def ablation():
        for r in rs:
            for c in r["cases"]:
                if "no_history" not in c["gains"]:
                    continue
                vals = []
                for k in ("no_history", "no_config", "no_mechanics"):
                    z = c["comparisons"][k]
                    vals += [c["gains"][k], delta(z["gain"]), z["changed"]]
                yield [
                    r["name"],
                    c["cid"],
                    group_name(c["kind"]),
                    c["pairs"],
                    c["gain"],
                    *vals,
                ]

    book.table(
        "模块消融",
        "冻结提交模型策略的输入消融",
        "对同一策略逐次屏蔽新增的历史、静态配置、机制输入。差值为完整模型减消融结果的百分点。原先验里已有的同类信息仍然保留。",
        [
            n("专精"),
            key("配置 ID", 15),
            st("留出组", 23),
            i("配对数"),
            g("完整提交模型"),
            *[
                a
                for k in ("历史", "配置", "机制")
                for a in (g("无" + k), pp(k + "差\n百分点"), i(k + "变化对数"))
            ],
        ],
        ablation(),
        2,
        "诊断",
    )

    def skill():
        for r in rs:
            for c in r["cases"]:
                for arm in ("v1", "v2"):
                    q = c["metrics"][arm]
                    row = [
                        r["name"],
                        c["cid"],
                        arm,
                        c["pairs"],
                        q["actions"],
                        q["waits"],
                        q["forced"],
                        q["infer"],
                        q["ns_per"] / 1e3 if q["infer"] else None,
                        q["potions"],
                        q["waves"],
                    ]
                    labels = r["configs"]["resources"]
                    for j in range(3):
                        row += (
                            [
                                labels[j],
                                q["gain"][j],
                                q["overflow"][j],
                                q["waste"][j]
                                if q["gain"][j] + q["overflow"][j]
                                else None,
                            ]
                            if j < len(labels)
                            else [None] * 4
                        )
                    yield row

    book.table(
        "资源与推理",
        "策略决策、等待和资源溢出",
        "推理时间为非强制决策的平均墙钟耗时，含旧先验和合法采样。资源浪费率用溢出量除以实际获得与溢出之和。角色专属的绕行记账不在内。",
        [
            n("专精"),
            key("配置 ID", 15),
            key("版本", 12),
            i("场数"),
            i("非零动作"),
            i("等待次数"),
            i("强制次数"),
            i("推理次数"),
            dec("推理 µs"),
            i("用药场次"),
            i("观测增援场次"),
            *[
                v
                for j in range(1, 4)
                for v in (
                    key(f"资源 {j}", 20),
                    dec(f"获得 {j}", 18),
                    dec(f"溢出 {j}", 17),
                    pct(f"浪费率 {j}"),
                )
            ],
        ],
        skill(),
        3,
        "诊断",
    )

    def features():
        for r in rs:
            q = r["signals"]
            yield [
                r["name"],
                yn(r["configs"]["prior"]),
                *[
                    q.get(k)
                    for k in (
                        "rows",
                        "choices",
                        "width",
                        "x_zero",
                        "x_const_nonzero",
                        "x_dynamic",
                        "x_between",
                        "x_duplicate_varied",
                        "x_inv_zero",
                        "x_inv_zero_varied",
                        "x_recovered",
                        "x_distinct_gain",
                        "z_padding",
                        "z_bound_zero",
                        "z_dynamic",
                        "z_duplicate_varied",
                        "config_varied",
                        "estimate_mae_s",
                    )
                ],
                yn(q["horizon_check"]),
            ]

    book.table(
        "特征审计",
        "训练前输入特征审计",
        "每专精五个训练样本各一场。常量只说明本次样本内没有变化。无旧权重时未做归一化检查。恢复是指输入重新可用，实际收益由消融评估。",
        [
            n("专精"),
            st("旧权重", 12),
            i("观测步"),
            i("可选步"),
            i("旧维数"),
            i("恒零"),
            i("恒非零"),
            i("场内变化"),
            i("仅跨场变化"),
            i("变化列重复"),
            i("归一化置零"),
            i("置零但变化"),
            i("恢复信号"),
            i("非重复恢复"),
            i("机制补位"),
            i("机制恒零"),
            i("机制场内变化"),
            i("机制重复"),
            i("配置变化"),
            dec("剩时估算\n平均绝对误差秒", 20),
            st("时钟复核", 14),
        ],
        features(),
        1,
        "诊断",
    )


def resources(book):
    d = book.d

    def timeline():
        for k, v in d["time"].items():
            group = d["resource"].get(k, {})
            yield [
                STAGES[k],
                v["seconds"],
                v["seconds"] / d["elapsed"],
                v["end"],
                field(group, "gpu_pct", "n"),
                *[
                    field(group, "gpu_pct", tag) / 100
                    if field(group, "gpu_pct", tag) is not None
                    else None
                    for tag in ("mean", "p95", "max")
                ],
                field(group, "vram_mib", "max"),
                field(group, "watts", "mean"),
                field(group, "free_gib", "min"),
            ]

    book.table(
        "耗时分布",
        "各阶段实际耗时及 GPU 抽样",
        "阶段时间来自控制器提交时间。GPU 利用率按采样点平均，短内核可能漏采。CPU 并发以独立进程树与 C++ 子进程记账核对。",
        [
            n("阶段", 29),
            dec("阶段秒数"),
            pct("耗时占比"),
            dec("累计秒数"),
            i("采样数"),
            pct("GPU 均值"),
            pct("GPU P95"),
            pct("GPU 最大"),
            dec("显存峰值 MiB", 19),
            dec("平均功率 W"),
            dec("磁盘最少 GiB", 18),
        ],
        timeline(),
        1,
        "方法",
    )

    def raw():
        for e in d["meter"]:
            yield [
                STAGES.get(e["phase"], e["phase"]),
                e["s"],
                e["sim_s"],
                e["gpu_pct"] / 100 if "gpu_pct" in e else None,
                e.get("vram_mib"),
                e.get("total_mib"),
                e.get("watts"),
                e["maxrss_kib"] / 1024,
                e["free_gib"],
            ]

    book.table(
        "监控采样",
        "训练控制器的定时间隔观测",
        "累计 SimC CPU 为已提交批次的 wait4 秒数。批量入账有延迟，不可按相邻两行直接换算为瞬时 CPU 利用率。",
        [
            n("阶段", 29),
            dec("累计秒数"),
            dec("累计 SimC CPU 秒", 21),
            pct("GPU 利用率"),
            dec("显存 MiB"),
            dec("显存容量 MiB", 19),
            dec("功率 W"),
            dec("主进程峰值 MiB", 20),
            dec("磁盘剩余 GiB", 18),
        ],
        raw(),
        1,
        "方法",
    )
    if d["cpu"]["intervals"]:
        book.table(
            "进程树",
            "独立抽样核对 CPU 使用",
            "只统计当前训练启动器及其后代。抽样未覆盖起始准备和最后回传，进程交接会产生小误差。时间为每个采样点最近一次的控制器计时。",
            [
                dec("截至约秒数"),
                dec("间隔秒数"),
                i("工作进程上限", 19),
                i("树内进程数"),
                i("读取缺失"),
                dec("CPU 秒数"),
                pct("CPU 占比"),
            ],
            (
                [
                    r[name]
                    for name in (
                        "end",
                        "duration",
                        "cores",
                        "processes",
                        "missed",
                        "cpu",
                        "fraction",
                    )
                ]
                for r in d["cpu"]["intervals"]
            ),
            1,
            "方法",
        )


def render(path, data):
    book = Book(path, data)
    rs = ranking(data)
    write_roster(book, rs)
    if data.get("third"):
        write_updates(book, rs)
    write_generalization(book, rs)
    write_domains(book, rs)
    write_fit(book, rs)
    write_diagnostics(book, rs)
    write_deployment(book, rs)
    write_behavior(book, rs)
    write_memory(book, rs)
    write_worst_replays(book, rs)
    resources(book)
    book.close()


def write_deployment(book, rs):
    d = book.d

    def budgets():
        for r in rs:
            for stage, o in r["cost"].items():
                yield [
                    r["name"],
                    "中途接管" if stage == "takeover" else "正常起手",
                    o["cells"],
                    o["pairs"],
                    o["pair_ms"],
                    o["pair_cpu"],
                    o["all_cpu"],
                    r["required"],
                    o["required_pairs"],
                    o["cpu_h"],
                    o["wall_h"],
                    yn(o["censored"]),
                ]

    book.table(
        "复测预算",
        "独立重测的算力估计",
        "按原版与提交模型两组实测 CPU 秒外推，含预热。每场景取三批设计样本量，按本轮有效仿真核数估算。新种子重测，不能补齐后合并。未含训练、其他对照或排队。",
        [
            n("专精"),
            st("起手类型"),
            i("已测场景"),
            i("实际配对数", 16),
            dec("毫秒 / 对"),
            dec("双组 CPU 秒", 17),
            dec("全部组 CPU 秒", 18),
            i("所需每批配对", 19),
            i("重测配对数", 19),
            dec("仿真核时"),
            dec("等效小时"),
            st("样本量超出规划上限", 23),
        ],
        budgets(),
        2,
        "方法",
    )
    if "inference" not in d:
        return

    def verification():
        for r in rs:
            t = d["inference"]["records"][r["key"]]
            yield [
                r["name"],
                r["key"],
                t["rows"],
                t["configs"],
                t["heroes"],
                t["masked"],
                t["illegal"],
                t["python_disagreements"],
                yn(t["bitwise_cpp"]),
                yn(t.get("ordered_exact")),
                t.get("legal_scores"),
                t.get("blas_score_outliers"),
                t.get("blas_value_outliers"),
                t["max_score_error"],
                t["max_value_error"],
                t["portable_us"]["p50"],
                t["portable_us"]["p95"],
                t["wide_us"]["p50"],
                t["wide_us"]["p95"],
                t["choices_changed"],
                t["weights"],
                t["bytes"],
                t["network"],
            ]

    book.table(
        "推理一致性",
        "Linux 单线程离线推理复核",
        "仅用训练库内可选技能至少两项的观测。逐条回放 C++20 两个编译版本及 PyTorch CPU。耗时单位为微秒，已预热，排除状态构造与输入输出。",
        [
            n("专精"),
            key("文件标识", 27),
            i("决策样本"),
            i("配置数"),
            i("英雄分支"),
            i("被屏蔽项"),
            i("非法动作"),
            i("与 PyTorch 选招不同", 23),
            st("两版 C++ 逐位相同", 22),
            st("顺序累加完全一致", 22),
            i("合法分数总数", 16),
            i("BLAS 分数超容差", 21),
            i("BLAS 价值超容差", 21),
            rate("分数最大绝对误差"),
            rate("价值最大绝对误差"),
            dec("独立版 P50"),
            dec("独立版 P95"),
            dec("桥接版 P50"),
            dec("桥接版 P95"),
            i("选招异于先验", 18),
            i("权重字节", 17),
            i("封装字节", 17),
            key("模型 SHA-256", 72),
        ],
        verification(),
        2,
        "诊断",
    )

    def imitations():
        for r in rs:
            t = d["inference"]["records"][r["key"]]
            for name, a in t["imitation"].items():
                yield [
                    r["name"],
                    "教师轨迹" if name == "teacher" else "DAgger",
                    a["n"],
                    a["v1"],
                    a["v2"],
                    a["v1"] / a["n"],
                    a["v2"] / a["n"],
                    100 * (a["v2"] - a["v1"]) / a["n"],
                ]

    book.table(
        "训练动作回放",
        "冻结权重与原版动作的一致性",
        "同一训练样本内对比两个版本的贪心决策。动作匹配不能证明实战收益或泛化。DAgger 标签来自独立的原版查询。无旧权重时先验是本次固定配置模仿结果。",
        [
            n("专精"),
            st("样本来源"),
            i("动作数"),
            i("先验匹配"),
            i("提交模型匹配"),
            pct("先验匹配率"),
            pct("提交模型匹配率"),
            pp("差异 / 百分点", 18),
        ],
        imitations(),
        2,
        "训练",
    )

    if "postflight" not in d:
        return

    def firsts():
        for r in rs:
            for o in d["postflight"]["openings"][r["key"]]:
                for label, arm in (
                    ("原版轨迹", "teacher"),
                    ("先验", "v1"),
                    ("提交模型", "v2"),
                ):
                    a = o[arm]
                    chain = "   ".join(
                        f"{x['time']:.2f} {x['action']}" for x in a["non_wait"][:6]
                    )
                    yield [
                        r["name"],
                        o["targets"],
                        o["seconds"],
                        label,
                        a["first"],
                        a["first_time"],
                        a["first_free"],
                        a["choices"],
                        a["voluntary_waits"],
                        chain,
                        o["seed"],
                        yn(o["native_match"]),
                        o["delta"],
                    ]

    book.table(
        "起手回放",
        "训练用固定配置的独立回放",
        "每种起手回放首个训练种子，不计入盲测。序列为桥接层报告的前六个非等待动作，含换目标。原版复现差值是本机与云端原版 DPS 之差。",
        [
            n("专精"),
            i("目标"),
            i("秒"),
            st("策略", 14),
            key("首个非等待动作", 31),
            dec("动作时刻"),
            key("首个自由选择", 31),
            i("自由选择步数", 17),
            i("主动等待次数", 18),
            ("相对秒数与动作名", "note", 81),
            seed("种子"),
            st("原版逐值复现"),
            rate("原版复现差值"),
        ],
        firsts(),
        1,
        "诊断",
        47,
    )

    def prefixes():
        for r in rs:
            t = d["postflight"]["takeovers"][r["key"]]
            yield [
                r["name"],
                t["profile"],
                t["pairs"],
                t["first_seed"],
                yn(t["prefix_equal"]),
                t["min_calls"],
                t["min_time"],
                t["max_time"],
                t["decision_count"],
                t["policy"],
            ]

    book.table(
        "封装接管",
        "导出的权重能否重新进入 SimC 对局",
        "训练配置，双波增援，27 秒后接管，44 秒嗜血，禁用药水。每专精三组独立种子，逐场核对三种策略的接管时刻、前缀伤害、调用及药水状态。只核对功能。",
        [
            n("专精"),
            key("配置", 16),
            i("配对数"),
            seed("首个种子"),
            st("原生前缀相同", 18),
            i("前缀最少选择", 18),
            dec("最早接管秒数"),
            dec("最晚接管秒数"),
            i("提交模型推理次数", 17),
            key("模型 SHA-256", 74),
        ],
        prefixes(),
        1,
        "诊断",
    )


def write_domains(book, rs):
    from .domains import BANDS, RATINGS

    def support():
        for r in rs:
            x = r["domain"]
            for field, label in RATINGS.items():
                yield [
                    r["name"],
                    label,
                    *x["ranges"][field],
                    x["configs"],
                    x["vectors"],
                    x["trinket_ids"],
                    x["weapon_ids"],
                    x["effect_spells"],
                    x["new_talents"],
                    x["new_equipment"],
                    x["new_vectors"],
                    x["out_of_range"],
                ]

    book.table(
        "副属性范围",
        "各专精训练时的初始属性范围",
        "只使用训练配置的 SimC 初始评级，四分位数按配置等权。未见场景数取主盲测，包含低装等。效果数量按非零法术编号去重。末四列在各属性行重复，不可相加。",
        [
            n("专精"),
            st("副属性", 12),
            dec("最小值"),
            dec("P25"),
            dec("P75"),
            dec("最大值"),
            i("训练配置数"),
            i("不同静态向量数", 19),
            i("饰品种类"),
            i("武器种类"),
            i("物品效果数"),
            i("天赋未见场景", 18),
            i("装备未见场景", 18),
            i("静态向量未见场景", 22),
            i("副属性超范围场景", 22),
        ],
        support(),
        2,
        "诊断",
    )

    def overlap():
        for r in rs:
            for c in r["cases"]:
                d = c["domain"]
                values = []
                for field in RATINGS:
                    values.extend([d["ratings"][field], BANDS[d["bands"][field]]])
                yield [
                    r["name"],
                    c["cid"],
                    group_name(c["kind"]),
                    c["hero_name"],
                    c["ilvl"],
                    c["gain"],
                    yn(d["new_talent"]),
                    yn(d["new_gear"]),
                    yn(d["new_vector"]),
                    d["min_talent_nodes"],
                    d["min_slots"],
                    yn(d["unseen_weapon"]),
                    yn(d["unseen_trinket"]),
                    yn(d["unseen_sets"]),
                    len(d["unseen_effects"]),
                    d["outside"],
                    *values,
                    series(d["unseen_effects"]),
                ]

    columns = []
    for label in RATINGS.values():
        columns.extend([dec(label + "评级"), st(label + "区间", 21)])
    book.table(
        "配置差异",
        "主盲测每个配置与训练集的重合程度",
        "天赋距离是节点等级绝对差之和的最小值。栏位距离只比较物品 ID，不含装等，两个最小值可来自不同配置。未见效果按物品法术编号去重，未见饰品和武器忽略左右栏位顺序。",
        [
            n("专精"),
            key("配置 ID", 14),
            st("留出组", 24),
            st("英雄天赋", 21),
            dec("装等"),
            g("提交模型收益"),
            st("新天赋"),
            st("新装备签名"),
            st("新静态向量"),
            i("最小天赋距离", 17),
            i("最小栏位距离", 17),
            st("未见武器"),
            st("未见饰品"),
            st("未见套装效果组合", 21),
            i("未见特效数"),
            i("副属性超范围项数", 22),
            *columns,
            key("未见特效编号", 36),
        ],
        overlap(),
        2,
        "诊断",
    )

    def groups():
        items = [
            (
                "个人 DPS 汇总",
                book.d["class_averages"].get("actor", {}).get("by_domain", {}),
            )
        ]
        items.extend((r["name"], r["by_domain"]) for r in rs)
        for label, gs in items:
            for tag, x in gs.items():
                yield [
                    label,
                    tag,
                    x["specs"],
                    x["cells"],
                    x["pairs"],
                    x["v1"],
                    x["gain"],
                    delta(x["gain"] - x["v1"]),
                    x["p10"],
                    x["worst"],
                    x["drop_rate"],
                    *[x["kinds"].get(k, 0) for k in GROUPS],
                ]

    book.table(
        "属性分层收益",
        "按初始属性、装备与效果分组的场景表现",
        "以各专精训练评级的 P25 和 P75 切分低中高区间。低于训练最小值和高于最大值的另列。组间重叠，配置、场景和天赋均可能不同。均值不能解释为单个属性的因果收益。",
        [
            n("专精 / 范围", 21),
            st("条件", 36),
            i("专精数"),
            i("场景数"),
            i("配对数"),
            g("先验收益"),
            g("提交模型收益"),
            pp("差异 / 百分点", 18),
            g("P10"),
            g("最差"),
            pct("退化率"),
            i("天赋组场景"),
            i("装备组场景"),
            i("联合组场景"),
            i("低装等组场景", 18),
        ],
        groups(),
        2,
        "诊断",
    )


def write_behavior(book, rs):
    if "behavior" not in book.d:
        return

    def rows():
        for r in rs:
            for v in book.d["behavior"]["records"][r["key"]]:
                for arm, label in (
                    ("teacher", "原版轨迹"),
                    ("v1", "先验"),
                    ("v2", "提交模型"),
                ):
                    q = v[arm]
                    yield [
                        r["name"],
                        v["hero"],
                        v["profile"],
                        v["targets"],
                        v["seconds"],
                        v["waves"],
                        label,
                        q["decisions"],
                        q["forced"],
                        q["wait"],
                        q["moves"],
                        q["wait"] / max(1, q["decisions"]),
                        q["max_run"],
                        q["start"],
                        q["elapsed"],
                        series(q["common"]),
                        yn(v["checks"]["native"]),
                        yn(v["checks"]["teacher"]),
                        yn(v["checks"]["prior"]),
                        v["seed"],
                    ]

    book.table(
        "训练等待复盘",
        "定位策略可能遗漏的决策",
        "每棵英雄树取先验训练侦察中收益最低的正常起手配置，固定首个种子。只数有选择的步骤。连续等待首尾跨度含其间强制步骤，不等于损失时间。可选不代表施放更优。",
        [
            n("专精"),
            st("英雄天赋", 22),
            key("训练配置", 17),
            i("目标"),
            i("秒"),
            i("增援波次"),
            st("策略", 16),
            i("自由选择"),
            i("强制步骤"),
            i("主动等待"),
            i("非等待非切换", 18),
            pct("等待比例"),
            i("最多连续等待", 18),
            dec("首个时刻"),
            dec("首尾跨度秒", 17),
            ("该段所有选择点均可用的动作", "note", 76),
            st("原版得分复现"),
            st("教师与原版相同", 19),
            st("先验得分复现"),
            seed("种子"),
        ],
        rows(),
        3,
        "诊断",
        43,
    )


def write_memory(book, rs):
    """Account for saved supervision without conflating action coverage with policy quality."""
    if "exposure" not in book.d["proof"]:
        return
    observed = book.d["proof"]["exposure"]["specs"]
    fields = {
        "haste_change": "急速评级变动",
        "cooldown": "技能未充满",
        "cast": "技能施法时间",
        "channel": "正在引导",
        "dot": "下跳计时",
        "in_flight": "飞行中",
        "pet": "活跃宠物",
        "resource_cap": "资源满",
        "overflow": "资源溢出",
        "lust": "嗜血剩余",
        "buff": "增益读数",
        "history": "满12步历史",
        "multi": "多目标",
    }

    def summaries():
        for r in rs:
            s = observed[r["key"]]
            yield [
                r["name"],
                s["configs"],
                s["rows"],
                s["teacher"],
                s["dagger"],
                s["changed"],
                s["changed"] / s["dagger"] if s["dagger"] else None,
                s["slots"],
                s["legal"],
                s["labeled"],
                s["missing"],
                *(s["signals"][k] / s["rows"] for k in fields),
            ]

    def actions():
        for r in rs:
            for a in observed[r["key"]]["actions"]:
                count = a["teacher"] + a["dagger"]
                support = (
                    "有监督" if count else ("可选未示范" if a["legal"] else "未见可选")
                )
                yield [
                    r["name"],
                    a["slot"],
                    a["name"],
                    support,
                    a["configs"],
                    a["legal"],
                    a["teacher"],
                    a["dagger"],
                    a["disagree"],
                    a["taken"],
                    count,
                ]

    book.table(
        "监督覆盖",
        "当前训练回放库的真实观测",
        "仅本轮保留的教师和 DAgger 行。右侧各项是扩展状态读数非零的行比例。零可表示未绑定、不适用或无事件。技能施法时间统计有读数的技能，不要求角色在施法。",
        [
            n("专精"),
            i("涉及配置"),
            i("保留行"),
            i("教师回放"),
            i("DAgger"),
            i("教师异议"),
            pct("异议比例"),
            i("动作槽"),
            i("曾可选"),
            i("有监督"),
            i("可选未示范"),
            *(pct(label, 18) for label in fields.values()),
        ],
        summaries(),
        1,
        "训练",
    )
    book.table(
        "动作覆盖",
        "每个动作在训练回放库中的可选与示范次数",
        "DAgger 异议按教师推荐的动作记账，策略选择按当时实际选招记账。含等待、换目标和预留槽位。未见监督不表示 PPO 未尝试，不证明技能有收益。",
        [
            n("专精"),
            i("动作编号"),
            key("动作", 34),
            st("覆盖", 18),
            i("可选配置"),
            i("可选行"),
            i("教师示范"),
            i("DAgger 推荐", 18),
            i("DAgger 异议", 18),
            i("DAgger 策略选择", 22),
            i("监督合计"),
        ],
        actions(),
        3,
        "训练",
    )


def write_worst_replays(book, rs):
    def rows():
        for r in rs:
            for phase, record in r["worst_replay"].items():
                a, b = record["lower"], record["upper"]
                names = r["configs"]["resources"]
                yield [
                    r["name"],
                    r["worst"],
                    "主测" if phase == "test" else "独立复测",
                    record["pairs"],
                    record["wins"],
                    record["gain"],
                    names[0] if names else "无",
                    *[
                        v
                        for q in (a, b)
                        for v in (
                            q["pairs"],
                            q["gain"],
                            q["native"],
                            q["v2"],
                            q["nonwait"],
                            q["waits"],
                            q["forced"],
                            q["waste"][0] if names else None,
                        )
                    ],
                ]

    book.table(
        "最差配置复测",
        "同一配置内的表现波动",
        "固定主测中均值最低的配置。两次评估各自按逐对相对收益排序，分别取底部与顶部四分之一。动作数为每场平均，非等待动作含换目标，等待含强制等待。只作事后诊断。",
        [
            n("专精"),
            key("配置"),
            st("评估"),
            i("总配对"),
            i("高于原版"),
            g("全场变化"),
            st("资源一"),
            *[
                k
                for label in ("低组", "高组")
                for k in (
                    i(label + "配对数"),
                    g(label + "变化"),
                    dec(label + "原版 DPS", 18),
                    dec(label + "提交模型 DPS", 18),
                    dec(label + "非等待数"),
                    dec(label + "等待数"),
                    dec(label + "强制数"),
                    pct(label + "资源一溢出", 19),
                )
            ],
        ],
        rows(),
        3,
        "诊断",
    )


def write_updates(book, rs):
    """Show distinct, diagnostic and unchanged policies without selecting on blind DPS."""
    from .changes import compare

    def compare_updates():
        for r in rs:
            yield [
                r["name"], "团队" if r["team"] else "个人", r["configs"]["train_configs"],
                r["training"]["games"], r["generations"], r["cpu"], r["cpu_share"], r["cpu_goal"],
                r["v1"], r["previous"], r["proposal"], r["all"]["gain"],
                delta(field(r, "paired_previous", "mean")), delta(field(r, "paired_proposal", "mean")),
                "沿用上轮" if r["retained"] else r["winner"], r["proposal_name"],
                r["heads"]["v2"]["head"], len(r["heads"]["v2"]["direct_skills"]),
                "、".join(r["heads"]["v2"]["direct_skills"]) or "无",
            ]

    book.table(
        "增量训练", "本轮新候选、上轮封存模型与正式提交",
        "同组盲测，收益列以原版为基准。开发集选定每专精唯一提交。新候选只作诊断，差值以百分点计。训练 CPU 包含筛选和回归，动态组不预设单专精比例。",
        [n("专精"), st("计分"), i("训练配置"), i("训练场数"), i("进化代数"),
         dec("训练 CPU 秒", 17), pct("实际占比"), pct("目标占比"), g("初代"), g("上轮封存"),
         g("训练新候选"), g("正式提交"), pp("提交减上轮", 18), pp("新候选减上轮", 18),
         st("提交来源", 22), st("新候选来源", 18), key("提交格式", 16), i("启用目标技能数", 20),
         key("定向技能", 76)],
        compare_updates(), 1, "训练",
    )

    def trajectory():
        for r in rs:
            t = r["supervision"]
            yield [
                r["name"],
                *(t.get(code + "_" + detail, 0) for code in ("teacher", "dagger")
                  for detail in ("directed", "choice", "secondary", "explicit")),
                t.get("policy_secondary", 0), t.get("policy_explicit", 0), t.get("correct_target_only", 0),
            ]
    book.table(
        "施法目标", "技能直接定向与显式切换目标",
        "只统计本轮保留的监督库。可选指一个技能具有多个合法目标。副目标施法不含切主目标，目标纠正只包括选招相同、目标不同的 DAgger 样本。",
        [n("专精"), *(i(prefix + name, 18) for prefix in ("教师", "DAgger")
                     for name in ("定向", "可选", "副目标", "切主目标")),
         i("查询时策略副目标", 20), i("查询时策略切目标", 20), i("仅目标不同", 16)],
        trajectory(), 1, "训练",
    )

    def paired():
        for r in rs:
            for c in r["cases"]:
                g0 = c["gains"]
                yield [
                    r["name"], c["cid"], group_name(c["kind"]), c["hero_name"], c["description"],
                    c["pairs"], c["dps"]["native"], c["dps"]["v1"], c["dps"].get("previous"),
                    c["dps"].get("proposal"), c["dps"]["v2"], g0["v1"], g0.get("previous"),
                    g0.get("proposal"), c["gain"],
                    delta(field(c, "comparisons", "previous", "gain")),
                    delta(field(c, "comparisons", "proposal", "gain")),
                    delta(field(c, "comparisons", "no_targets", "gain")),
                ]
    book.table(
        "同场对照", "冻结权重的逐场配对重测",
        "各列均为主测三批种子的均值。增辉使用固定团队总 DPS。三项差值均以原版为分母，最后一项为提交减关闭直接定向，未安排消融的格子留空。",
        [n("专精"), key("编号", 16), st("泛化类型", 22), st("英雄天赋", 24), key("场景", 48),
         i("配对数"), dec("原版 DPS"), dec("初代 DPS"), dec("上轮 DPS"), dec("新候选 DPS"), dec("提交 DPS"),
         g("初代收益"), g("上轮收益"), g("新候选收益"), g("提交收益"),
         pp("提交减上轮", 18), pp("新候选减上轮", 18), pp("直接定向增量", 18)],
        paired(), 2, "独立评估",
    )

    def effects():
        for row, group, label, unit, base, count, values in compare(rs, full=True):
            multiplier = 100 if unit == "rate" else 1
            def diff(l, r):
                return None if l is None or r is None else l - r
            yield [
                row["name"], group, label, base, count, "%" if unit == "rate" else "次或层",
                *(v * multiplier if v is not None else None
                  for v in (values.get("previous"), values.get("proposal"), values["v2"],
                            diff(values["v2"], values.get("previous")),
                            diff(values.get("proposal"), values.get("previous")))),
            ]
    if any("mechanisms" in s for s in rs):
        book.table(
            "机制诊断", "毒药与流血、符文和被动触发、漩涡武器与重置",
            "以实际配对战斗汇总。比率列按百分数显示，差值单位为百分点。状态覆盖按决策帧或目标槽统计。接管前的事件计入全场。条件组可能重叠。",
            [n("专精"), st("场景", 18), st("指标", 28), st("分母", 30), i("每组场数"), st("单位", 14),
             dec("上轮"), dec("新候选"), dec("提交"), dec("提交减上轮", 17), dec("新候选减上轮", 18)],
            effects(), 2, "独立评估",
        )
