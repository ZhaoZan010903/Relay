"""Regenerate the four README figures with Python 3.10+ and no extra packages."""
import argparse
import csv
import json
from hashlib import sha256
from io import BytesIO
from struct import unpack_from
from zipfile import ZipFile
from html import escape
from pathlib import Path
from statistics import fmean, quantiles

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "results"
INK, MUTED, GRID = "#172e44", "#425970", "#dce4ec"
BLUE, TEAL, RUST = "#215b95", "#006b60", "#ad401f"
FONT = "Arial, Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif"


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


class SVG:
    def __init__(self, height, title, description):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" '
            f'width="920" height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<g font-family="{FONT}" style="font-variant-numeric:tabular-nums">',
        ]

    def text(self, x, y, label, size=16, color=INK, bold=False, align="start"):
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(label))}</text>'
        )

    def box(self, x, y, w, h, fill, border="none", r=0):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'fill="{fill}" stroke="{border}" rx="{r}"/>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1):
        self.items.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, radius, color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    def arrow(self, coords):
        self.items.append(f'<path d="{coords}" fill="none" stroke="{MUTED}" '
                          'stroke-width="1.7" marker-end="url(#tip)"/>')

    def render(self):
        return "\n".join(self.items + ["</g>", "</svg>", ""])


def arrows(g):
    g.items.append('<defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" '
                   'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                   f'<path d="M0 0L10 5L0 10Z" fill="{MUTED}"/></marker></defs>')


def node(g, x, y, width, title, detail, tone=INK, height=72):
    palette = {INK: ("#f5f7fa", "#c8d2de"), BLUE: ("#edf4fc", "#abc6e0"),
               TEAL: ("#eaf7f3", "#9fcabc")}
    g.box(x, y, width, height, *palette[tone], 6)
    g.text(x+width/2, y+height/2-5, title, 17.5, tone, True, "middle")
    g.text(x+width/2, y+height/2+19, detail, 15.5, INK, False, "middle")


def decision():
    g = SVG(488, "Relay 的单步决策流程", "每个专精加载一份策略。模型从合法动作中选一个，"
            "再按技能可用目标和训练状态确定目标槽。模拟器执行并更新下一帧。")
    arrows(g)
    g.text(22, 32, "决策流程", 22, INK, True)
    g.text(896, 31, "一次调用返回一个动作和一个目标槽", 16, MUTED, False, "end")
    g.line(22, 49, 898, 49)
    g.text(53, 79, "01   构造输入", 16, BLUE, True)
    g.text(360, 79, "02   选择动作", 16, BLUE, True)
    g.text(660, 79, "03   检查目标", 16, BLUE, True)
    node(g, 53, 96, 240, "当前战斗状态", "角色配置、观测、12 步历史")
    node(g, 360, 96, 240, "运行当前专精的策略", "仅在合法动作中取最高分", BLUE)
    node(g, 660, 96, 236, "读取所选动作的目标掩码", "合法槽位范围为 0 至 7")
    g.arrow("M293 132H356")
    g.arrow("M600 132H656")
    g.line(778, 168, 778, 198, MUTED, 1.7)
    g.line(173, 198, 778, 198, MUTED, 1.7)
    for x in (173, 480, 778):
        g.arrow(f"M{x} 198V221")
    node(g, 53, 225, 240, "无需敌方目标", "返回 −1", INK, 80)
    node(g, 360, 225, 240, "单目标或未启用目标评分", "优先当前合法目标，再取最小槽", INK, 80)
    node(g, 660, 225, 236, "多目标且已启用评分", "返回得分最高的合法槽", TEAL, 80)
    for x in (173, 480, 778):
        g.line(x, 305, x, 331, MUTED, 1.7)
    g.line(173, 331, 778, 331, MUTED, 1.7)
    g.arrow("M480 331V353")
    g.box(164, 357, 632, 54, "#eaf7f3", "#9fcabc", 6)
    g.text(480, 390, "模拟器执行所选动作，更新目标列表、冷却、资源和决策历史", 18, TEAL, True, "middle")
    g.arrow("M164 384H23V132H49")
    g.text(37, 377, "下一帧", 16, MUTED, True)
    g.line(22, 435, 898, 435)
    g.text(22, 467, "回放示例", 16, BLUE, True)
    g.text(121, 467, "野性德鲁伊  ·  10 个合法动作  →  割裂  →  3 个可选敌人  →  对槽 2 施法，主目标仍为槽 0", 16)
    return g.render()


def network():
    """Read widths from the released actor and check the matching head and schema."""
    key = "druid_feral"
    path = "actors/" + key + ".relay"
    root = OUT.parent
    actor = (root / path).read_bytes()
    meta = json.loads((root / "index.json").read_bytes())["models"][key]
    assert sha256(actor).hexdigest() == meta["files"][path]
    with ZipFile(BytesIO(actor)) as archive:
        base, head = (archive.read(name) for name in ("v1.rly", "v2.head"))
    assert base[:8] == b"RLYACT01" and head[:8] == b"RLYV3R01"
    n, h1, h2, count, tag, mode = unpack_from("<6I", base, 8)
    width, actions, config, schema, flags, crc = unpack_from("<6I", head, 8)
    assert (n, count, tag) == (width, actions, schema)
    assert (n, count, tag) == (meta["features"], meta["actions"], meta["schema_id"])
    assert mode == 0 and flags == 23 and crc == unpack_from("<I", base, len(base)-4)[0]
    assert "rip" in meta["direct_skills"]
    g = SVG(662, "野性德鲁伊的冻结基础网络与残差网络",
            "两层冻结感知机输出基础分数。五路特征拼接为 112 维，融合为 48 维状态。"
            "策略使用动作修正、技能局部修正和条件目标评分，并输出辅助价值。")
    arrows(g)
    g.text(22, 33, "野性德鲁伊的网络结构", 22, INK, True)
    g.text(898, 32, "单帧前向计算  ·  数字表示向量维度", 16, MUTED, False, "end")
    g.line(22, 49, 898, 49)
    g.text(22, 78, "A    冻结基础网络", 17, BLUE, True)
    g.text(898, 78, "v1.rly", 16, MUTED, False, "end")
    for i,(title, dim) in enumerate((("角色状态",f"x  ·  {n}"),("全连接 + ReLU",f"{n} → {h1}"),
                                    ("全连接 + ReLU",f"{h1} → {h2}"),("动作基础分",f"{h2} → {count}"))):
        x = 22 + i*231
        node(g, x, 94, 183, title, dim, BLUE)
        if i:
            g.arrow(f"M{x-48} 130H{x-4}")
    g.text(22, 207, "B    残差特征编码与融合", 17, BLUE, True)
    g.text(898, 207, "v2.head  ·  RLYV3R01", 16, MUTED, False, "end")
    encoders = (("角色状态 x",f"{n} → 32"),("合法性与基础分差",f"{2*count} → 16"),
                ("静态配置",f"{config} → 24"),("动态机制 z","256 → 24"),("历史编码","132 → 16"))
    for i, (label, dimensions) in enumerate(encoders):
        y = 225 + i*43
        g.box(22, y, 274, 36, "#f2f6fa", "none", 4)
        g.text(34, y+24, label)
        g.text(281, y+24, dimensions, 16, BLUE, True, "end")
        g.line(296, y+18, 320, y+18, MUTED, 1.5)
    g.line(320, 243, 320, 415, MUTED, 1.5)
    g.arrow("M320 329H342")
    node(g, 346, 293, 146, "拼接 + ReLU", "112 维", BLUE)
    g.arrow("M492 329H521")
    node(g, 525, 293, 155, "全连接 + ReLU", "112 → 64", BLUE)
    g.arrow("M680 329H710")
    node(g, 714, 293, 184, "线性投影", "64 → 48", BLUE)
    node(g, 346, 391, 220, "专精与目标扩展 m", "128 → 48", INK)
    g.arrow("M566 427H710")
    g.arrow("M806 365V387")
    node(g, 714, 391, 184, "相加 + ReLU", "48 维状态", TEAL)
    g.text(22, 503, "C    输出分支", 17, TEAL, True)
    g.line(806, 463, 806, 508, MUTED, 1.7)
    g.line(158, 508, 806, 508, MUTED, 1.7)
    for x in (158, 460, 762):
        g.arrow(f"M{x} 508V528")
    node(g, 22, 532, 272, "动作修正与价值", f"48 → {count} 个修正值 + 1 个价值", TEAL)
    node(g, 324, 532, 272, "技能局部修正", "48 → 4，与技能特征做内积", TEAL)
    node(g, 626, 532, 272, "条件目标评分", "48 → 24，与候选目标特征匹配", TEAL)
    g.text(22, 640, "最终动作分", 16, BLUE, True)
    g.text(134, 640, "=  基础分  +  4 ×（动作修正 + 技能局部修正）", 17)
    g.text(898, 640, "价值只用于训练", 16, MUTED, False, "end")
    return g.render()


def forest(studies):
    n = len(studies)
    g = SVG(146+26*n, "26 个专精的个人 DPS 相对变化",
            "每个专精 24 个盲测场景。圆点和横线分别表示平均变化和固定场景下的 95% 描述区间。")
    g.text(22, 34, "个人 DPS 相对原版 APL 的变化", 22, INK, True)
    g.text(896, 33, "26 个专精 × 24 个场景", 16, MUTED, False, "end")
    g.line(22, 49, 898, 49)
    g.text(22, 79, "专精", 16, MUTED, True)
    g.text(700, 79, "均值", 16, MUTED, True, "end")
    g.text(898, 79, "95% 描述区间", 16, MUTED, True, "end")
    bottom = 92 + n*26

    def pos(value):
        if not -8 <= value <= 4:
            raise ValueError("Update the figure scale")
        return 162 + (value + 8)*38

    for i in range(n):
        if i % 2 == 0:
            g.box(18, 92+i*26, 884, 26, "#f5f8fb")
    for v in range(-8, 5, 2):
        x = pos(v)
        tick = f"{v:+d}%".replace("-", "−") if v else "0%"
        g.line(x, 89, x, bottom, MUTED if v==0 else GRID, 1.6 if v==0 else 1)
        g.text(x, 79, tick, 15, INK if v==0 else MUTED, v==0, "middle")
    for i, (name, mu, lo, hi) in enumerate(studies):
        y = 105+i*26
        color = TEAL if mu >= 0 else RUST
        g.text(22, y+5.5, name, 16)
        g.line(pos(lo), y, pos(hi), y, color, 2)
        for end in (lo, hi):
            g.line(pos(end), y-4, pos(end), y+4, color, 1.45)
        g.dot(pos(mu), y, 3.6, color)
        g.text(700, y+5.5, signed(mu)+"%", 16, color, True, "end")
        g.text(898, y+5.5, f"[{signed(lo)}%,  {signed(hi)}%]", 15.5, MUTED, False, "end")
    g.line(22, bottom+5, 898, bottom+5)
    g.text(22, bottom+34, "零线为原版策略。左侧表示平均 DPS 降低，右侧表示提高。", 16, MUTED)
    return g.render()


def ranges(rows):
    g = SVG(396, "个人计分场景中相对变化的分布",
            "四组各 156 个场景。线段表示第 10 至 90 百分位数，圆点表示中位数。")
    g.text(22, 34, "不同配置下的场景分布", 22, INK, True)
    g.text(898, 33, "相对原版 APL 的个人 DPS 变化", 16, MUTED, False, "end")
    g.line(22, 49, 898, 49)
    for x, title in ((693, "P10"), (791, "中位数"), (892, "P90")):
        g.text(x, 82, title, 16, MUTED, True, "end")
    g.text(22, 82, "配置", 16, MUTED, True)

    def pos(value):
        if not -5 <= value <= 3:
            raise ValueError("Update the figure scale")
        return 164 + (value+5)*54

    for v in range(-5, 4):
        x = pos(v)
        g.line(x, 98, x, 328, MUTED if v==0 else GRID, 1.6 if v==0 else 1)
        label = f"{v:+d}%".replace("-", "−") if v else "0%"
        g.text(x, 82, label, 15, INK if v==0 else MUTED, v==0, "middle")
    groups = [("talent","未见天赋"),("gear","未见装备"),("joint","天赋与装备均新"),
              ("low","低装等外推"),(None,"个人场景合计")]
    for i,(kind,label) in enumerate(groups):
        scores = [v for _,k,v in rows if kind is None or k==kind]
        assert len(scores)==(624 if kind is None else 156)
        lo, median, hi = quantiles(scores, n=10, method="inclusive")[::4]
        y = 120 + 45*i + (11 if kind is None else 0)
        color = BLUE if kind else INK
        if not kind:
            g.line(22, 280, 898, 280)
        g.text(22, y+6, label, 16.5, INK, not kind)
        g.line(pos(lo), y, pos(hi), y, color, 2.6)
        for end in (lo, hi):
            g.line(pos(end), y-6, pos(end), y+6, color, 2)
        g.dot(pos(median), y, 6, color)
        for x,v in zip((693,791,892),(lo,median,hi)):
            g.text(x, y+6, signed(v)+"%", 16, color, x==791 or not kind, "end")
    g.line(22, 342, 898, 342)
    g.text(22, 375, "每组 156 个场景。横线覆盖第 10 至第 90 百分位，圆点表示中位数。", 16, MUTED)
    return g.render()


def load(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify files without writing")
    args = parser.parse_args()
    rows = [(r["spec"], r["kind"], 100*(float(r["relay_dps"])/float(r["native_dps"])-1))
            for r in load("blind.csv") if r["metric"]=="actor_dps"]
    studies = []
    for r in load("Relay-Gen3.csv"):
        if r["计分口径"] != "个人":
            continue
        group = [v for spec, _, v in rows if spec == r["模型名"]]
        assert len(group) == 24
        mu = fmean(group)
        assert abs(mu-float(r["提交模型相对原版(%)"])) < 1e-6
        lo, hi = float(r["95%下限(%)"]), float(r["95%上限(%)"])
        assert lo <= mu <= hi
        studies.append((r["专精"], mu, lo, hi))
    assert len(studies) == 26 and len(rows) == 624
    studies.sort(key=lambda row: -row[1])
    for name, svg in (("decision", decision()), ("network", network()),
                      ("specializations", forest(studies)),
                      ("distribution", ranges(rows))):
        path = OUT / (name + ".svg")
        if args.check:
            if path.read_bytes() != svg.encode("utf-8"):
                raise SystemExit(f"Figure differs: {name}")
        else:
            path.write_bytes(svg.encode("utf-8"))
    print("Verified 624 individual scenarios, 26 specialization means and 4 figures.")


if __name__ == "__main__":
    main()
