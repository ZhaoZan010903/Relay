"""Regenerate the three README figures with Python 3.10+ and no extra packages."""
import argparse
import csv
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


def architecture():
    g = SVG(322, "单步决策与环境反馈", "模拟器提供观测和合法性约束。基础网络与残差网络计算动作分数，"
            "策略先选动作，再确定目标，模拟器执行并更新状态。")
    g.items.append('<defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" '
                   'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                   f'<path d="M0 0L10 5L0 10Z" fill="{MUTED}"/></marker></defs>')
    for x, count, title in [(24,"01","环境观测"),(246,"02","专精策略"),(504,"03","动作选择"),(724,"04","目标选择")]:
        g.text(x, 34, count, 16, BLUE, True)
        g.text(x+30, 34, title, 18, INK, True)
    g.line(24, 49, 896, 49)
    g.box(24, 72, 175, 170, "#f3f6fa", "#c5d0db", 5)
    for i, label in enumerate(["角色与技能状态", "天赋与装备配置", "近期动作与机制", "合法动作和目标"]):
        g.text(111, 107+i*37, label, 17, INK, False, "middle")
    g.box(246, 64, 204, 74, "#eef5fc", "#b8d0e7", 5)
    g.text(348, 93, "冻结基础网络", 18, BLUE, True, "middle")
    g.text(348, 119, "计算各动作基础分", 16, INK, False, "middle")
    g.box(246, 177, 204, 74, "#eef5fc", "#b8d0e7", 5)
    g.text(348, 206, "残差网络", 18, BLUE, True, "middle")
    g.text(348, 232, "估计各动作修正量", 16, INK, False, "middle")
    g.arrow("M199 101H242")
    g.arrow("M199 214H242")
    g.arrow("M348 138V173")
    g.arrow("M450 101H476V132H500")
    g.arrow("M450 214H476V185H500")
    for x, lines in [(504, ["合并分数","排除不可用动作","取最高分动作"]),
                     (724, ["确定目标","仅比较合法目标","返回动作与槽号"])]:
        g.box(x, 96, 172, 123, "#edf7f4", "#a9cec2", 5)
        for i, label in enumerate(lines):
            g.text(x+86, 129+i*32, label, 18 if i==0 else 16, TEAL if i==0 else INK, i==0, "middle")
    g.arrow("M676 158H720")
    g.arrow("M810 219V287H111V246")
    g.box(278, 267, 364, 40, "#ffffff")
    g.text(460, 293, "模拟器执行动作，更新状态并推进战斗时间", 17, MUTED, False, "middle")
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
    for name, svg in (("decision", architecture()), ("specializations", forest(studies)),
                      ("distribution", ranges(rows))):
        path = OUT / (name + ".svg")
        if args.check:
            if path.read_bytes() != svg.encode("utf-8"):
                raise SystemExit(f"Figure differs: {name}")
        else:
            path.write_bytes(svg.encode("utf-8"))
    print("Verified 624 individual scenarios, 26 specialization means and 3 figures.")


if __name__ == "__main__":
    main()
