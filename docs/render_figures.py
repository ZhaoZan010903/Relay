"""Build the six SVG figures with Python 3.10+. Optional PNG export uses Playwright."""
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
    def __init__(self, height, title, description, width=920):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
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


def panel(g, x, y, w, h, title, detail="", tone=INK, planned=False, size=22):
    fill, border = {
        INK: ("#f5f7fa", "#8195a8"),
        BLUE: ("#edf4fc", "#7298c0"),
        TEAL: ("#e3f5ef", "#00796b"),
    }[tone]
    dash = ' stroke-dasharray="6 4"' if planned else ""
    g.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" '
                   f'fill="{fill}" stroke="{border}" stroke-width="1.6"{dash}/>')
    mid = x+w/2
    g.text(mid, y+h/2+7-(13 if detail else 0), title, size, tone, True, "middle")
    if detail:
        g.text(mid, y+h/2+21, detail, 19, INK, False, "middle")


def system_overview():
    """Conceptual integration boundary. Only the micro policy is in this release."""
    g = SVG(824, "Relay 战斗系统总览", "规划中的决策系统由感知、知识与记忆构建战斗状态。"
            "预测与宏观决策为各动作分支提供依据，仲裁后执行。当前发布的是微观输出策略。",
            width=520)
    arrows(g)
    g.text(22, 36, "战斗系统总览", 27, INK, True)
    g.box(23, 56, 22, 15, "#e3f5ef", TEAL, 2)
    g.text(54, 71, "已发布的策略", 19, TEAL, True)
    g.items.append('<rect x="259" y="56" width="22" height="15" rx="2" fill="#f5f7fa" '
                   'stroke="#657f98" stroke-width="1.8" stroke-dasharray="5 3"/>')
    g.text(291, 71, "规划中的模块", 19, MUTED)
    g.line(22, 88, 498, 88)
    for x, label in ((38, "视觉感知"), (196, "副本知识库"), (354, "长期记忆")):
        panel(g, x, 108, 145, 55, label, planned=True, size=21)
        g.arrow(f"M{x+72.5} 163V190")
    panel(g, 38, 194, 461, 75, "数据中台 · 统一战斗状态",
          "角色、目标、冷却、队友和副本阶段", planned=True)
    for x in (141, 396):
        g.arrow(f"M{x} 269V300")
    panel(g, 38, 304, 206, 76, "战斗预测", "伤害与增援时机", BLUE, True)
    panel(g, 293, 304, 206, 76, "宏观决策", "爆发与资源分配", BLUE, True)
    g.arrow("M244 342H289")
    g.line(141, 380, 141, 397, MUTED, 1.7)
    g.line(141, 397, 396, 397, MUTED, 1.7)
    g.line(396, 380, 396, 397, MUTED, 1.7)
    g.arrow("M268 397V415")
    g.box(38, 419, 461, 196, "#f8fafc", "#b8c9d8", 7)
    g.text(268, 447, "并行生成候选动作", 19, MUTED, True, "middle")
    panel(g, 49, 459, 214, 68, "微观输出", "技能与施法目标", TEAL)
    panel(g, 274, 459, 214, 68, "生存决策", "减伤与自疗", planned=True)
    panel(g, 49, 535, 214, 68, "打断与控制", "读条与控制优先级", planned=True)
    panel(g, 274, 535, 214, 68, "走位规避", "危险区与移动方向", planned=True)
    g.arrow("M268 615V644")
    panel(g, 38, 648, 461, 74, "动作仲裁", "检查可用性，按时限与优先级处理冲突", BLUE, True)
    g.arrow("M268 722V751")
    panel(g, 38, 755, 461, 49, "键鼠执行与环境反馈", planned=True)
    g.arrow("M38 780H13V136H34")
    return g.render()


def pipeline():
    g = SVG(724, "第三代训练、封存与推理", "通过外部 SimC 获取原版示范和策略轨迹，"
            "监督学习和策略优化产生候选。开发集选定每个专精一份权重，盲测与离线回放均只读取封存权重。",
            width=520)
    arrows(g)
    g.text(22, 36, "第三代模型全流程", 27, INK, True)
    g.text(497, 35, "Relay Gen 3", 19, BLUE, True, "end")
    g.line(22, 53, 498, 53)
    panel(g, 21, 72, 478, 73, "训练配置与场景采样", "天赋、装备、目标数量、增援与起手状态")
    g.arrow("M260 145V169")
    panel(g, 21, 173, 478, 73, "外部 SimulationCraft 仿真", "原版动作示范、策略轨迹和整场得分", BLUE)
    for x in (135, 385):
        g.arrow(f"M{x} 246V271")
    panel(g, 21, 275, 228, 78, "模仿学习", "行为克隆与 DAgger", BLUE)
    panel(g, 271, 275, 228, 78, "强化学习", "配对整场回报与 PPO", BLUE)
    g.line(135, 353, 135, 368, MUTED, 1.7)
    g.line(385, 353, 385, 368, MUTED, 1.7)
    g.line(135, 368, 385, 368, MUTED, 1.7)
    g.arrow("M260 368V385")
    panel(g, 21, 389, 478, 73, "进化搜索与候选筛选", "参数交叉、扰动与复测", BLUE)
    g.arrow("M260 462V485")
    panel(g, 21, 489, 478, 73, "开发集选模与权重封存", "27 个专精，每个专精保留一份策略", TEAL)
    for x in (135, 385):
        g.arrow(f"M{x} 562V590")
    panel(g, 21, 594, 228, 79, "盲测评估", "648 个配对场景", INK)
    panel(g, 271, 594, 228, 79, "C++20 离线推理", "返回动作与目标槽", TEAL, size=21)
    g.text(260, 706, "盲测与推理读取相同权重，盲测结果不参与选模。", 18.5, MUTED, False, "middle")
    return g.render()


def write_pngs(graphs):
    """Optional publication step. Browser fonts may differ across operating systems."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 960, "height": 1000}, device_scale_factor=1.5)
        for name, svg in graphs:
            page.set_content('<!doctype html><html lang="zh-CN"><meta charset="UTF-8">'
                             '<body style="margin:0">' + svg + '</body></html>')
            page.evaluate("document.fonts.ready")
            page.locator("svg").screenshot(path=OUT / (name + ".png"))
        browser.close()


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


def network_shapes():
    """Check all published binary pairs, then report the dimensions used by Figure 3."""
    root = OUT.parent
    models = json.loads((root / "index.json").read_bytes())["models"]
    if len(models) != 27:
        raise ValueError("Expected the 27 published specializations")
    rows = []
    for key, meta in sorted(models.items()):
        path = "actors/" + key + ".relay"
        actor = (root / path).read_bytes()
        if sha256(actor).hexdigest() != meta["files"][path]:
            raise ValueError(f"Actor digest differs: {key}")
        with ZipFile(BytesIO(actor)) as archive:
            base, head = (archive.read(name) for name in ("v1.rly", "v2.head"))
        d, h1, h2, k, tag, mode = unpack_from("<6I", base, 8)
        width, actions, cfg, schema, flags, crc = unpack_from("<6I", head, 8)
        extended = head[:8] == b"RLYV3R01"
        directed = bool(flags & 16)
        if (base[:8] != b"RLYACT01" or head[:8] not in (b"RLYV3R01", b"RLYV2R02")
                or head[:8].decode() != meta["head_format"] or mode or flags not in (7, 23)
                or (width, actions, cfg, schema) != (d, k, 656, tag)
                or (d, k, tag) != (meta["features"], meta["actions"], meta["schema_id"])
                or crc != unpack_from("<I", base, len(base)-4)[0]):
            raise ValueError(f"Unexpected architecture: {key}")

        # Exclude file headers, CRCs, fixed normalization buffers, and per-action gates.
        frozen = (d+1)*h1 + (h1+1)*h2 + (h2+1)*k
        residual = (4*k + (d+1)*32 + (2*k+1)*16 + (cfg+1)*24 + 257*24 + 133*16
                    + 113*64 + 65*48 + 49*4 + 49*(k+1))
        buffers = 3*d + 256 + 7
        if extended:
            residual += 129*48 + 49*24 + k*24
            buffers += k
        if len(base) != 36+4*(2*d+frozen) or len(head) != 36+4*(residual+buffers):
            raise ValueError(f"Parameter count differs: {key}")
        gates = unpack_from(f"<{k}f", head, len(head)-4-4*k) if extended else ()
        if (any(g not in (0., 1.) for g in gates) or directed != any(gates)
                or sum(gates) != len(meta["direct_skills"])):
            raise ValueError(f"Target gate count differs: {key}")
        rows.append(dict(spec=key, d=d, h1=h1, h2=h2, k=k, extended=extended,
                         directed=directed, base=frozen, residual=residual, total=frozen+residual))
    return rows


def network():
    rows = network_shapes()
    extended = sum(row["extended"] for row in rows)
    directed = sum(row["directed"] for row in rows)

    def extent(key):
        values = [r[key] for r in rows]
        return f"{min(values)}–{max(values)}"

    g = SVG(1084, "Relay Gen 3 专精策略网络架构",
            "冻结网络给出动作基础分。五路编码拼接为 112 维，投影并融合为 48 维状态。"
            "全局和技能修正叠加至基础分。选择合法动作后，按技能确定目标槽。", width=520)
    arrows(g)
    g.text(22, 36, "残差策略网络", 27, INK, True)
    g.text(498, 35, "Relay Gen 3", 19, BLUE, True, "end")
    g.line(22, 53, 498, 53)

    def heading(y, letter, name, detail):
        g.box(31, y-21, 27, 27, INK, "none", 5)
        g.text(44.5, y, letter, 19, "#ffffff", True, "middle")
        g.text(70, y, name, 22, INK, True)
        g.text(498, y, detail, 18, MUTED, False, "end")

    heading(88, "A", "冻结基础网络", "隐藏层激活函数为 ReLU")
    for i, (title, key) in enumerate((("输入 d", "d"), ("隐层 h₁", "h1"),
                                      ("隐层 h₂", "h2"), ("动作数 K", "k"))):
        x = 31 + 123*i
        panel(g, x, 109, 98, 76, title, extent(key), BLUE, size=19)
        if i:
            g.arrow(f"M{x-25} 147H{x-4}")
    # The base logits enter the choice encoder and also bypass the entire residual network.
    g.arrow("M449 185V203H14V849H27")
    g.text(259, 228, "基础分数 b 同时参与动作编码与最终评分", 18, BLUE, False, "middle")
    heading(272, "B", "残差状态编码", "五路独立投影")
    inputs = (("角色观测 x", "d → 32"), ("合法性与分差", "2K → 16"),
              ("角色配置", "656 → 24"), ("动态机制 z", "256 → 24"),
              ("历史编码", "132 → 16"))
    for i, (label, dim) in enumerate(inputs):
        y = 294+i*46
        g.box(31, y, 252, 39, "#f0f4f9", "none", 5)
        g.text(43, y+26, label, 19)
        g.text(272, y+26, dim, 19, BLUE, True, "end")
        g.line(283, y+19.5, 302, y+19.5, MUTED, 1.7)
    g.arrow("M14 359.5H28")
    g.line(302, 313.5, 302, 497.5, MUTED, 1.7)
    g.arrow("M302 405.5H323")
    g.box(327, 294, 171, 223, "#edf4fc", "#7298c0", 7)
    for i, (label, dim) in enumerate((("拼接 + ReLU", "112 维"), ("全连接 + ReLU", "64 维"),
                                      ("线性投影", "48 维"))):
        y = 323+74*i
        if i:
            g.line(339, y-29, 486, y-29, "#bfcee0")
        g.text(412.5, y, label, 19, BLUE, True, "middle")
        g.text(412.5, y+27, dim, 20, INK, False, "middle")
    g.arrow("M412.5 517V540")
    panel(g, 31, 544, 252, 74, "扩展特征 m", f"128 → 48  ·  {extended} 份权重", INK, size=21)
    g.arrow("M283 581H323")
    panel(g, 327, 544, 171, 74, "相加 + ReLU", "状态 s · 48 维", BLUE, size=20)
    heading(661, "C", "输出分支", "")
    g.line(412.5, 618, 412.5, 680, MUTED, 1.7)
    g.line(105, 680, 424, 680, MUTED, 1.7)
    heads = (("全局修正", "48 → K + 1", "含辅助价值"),
             ("局部修正", "48 → 4", "技能特征内积"),
             ("目标评分", "48 → 24", "按技能启用"))
    for i, (title, dim, detail) in enumerate(heads):
        x = 31 + i*159.5
        mid = x + 74
        g.arrow(f"M{mid} 680V700")
        g.box(x, 704, 148, 99, "#e3f5ef", TEAL, 7)
        g.text(mid, 732, title, 21, TEAL, True, "middle")
        g.text(mid, 762, dim, 19, INK, False, "middle")
        g.text(mid, 789, detail, 18, MUTED, False, "middle")
    for x in (105, 264.5):
        g.arrow(f"M{x} 803V829")
    panel(g, 31, 833, 307.5, 78, "动作评分与选择", "基础分 + 4 ×（全局 + 局部）", TEAL, size=21)
    g.arrow("M184.75 911V937")
    g.line(424, 803, 424, 832, MUTED, 1.7)
    g.arrow("M424 911V937")
    g.text(424, 858, f"{directed} 个专精", 19, TEAL, True, "middle")
    g.text(424, 892, "部分技能", 18, MUTED, False, "middle")
    panel(g, 31, 941, 467, 77, "按所选动作确定目标槽", "启用评分时比较各槽位，否则优先合法主目标", INK, size=21)
    g.text(264.5, 1061, "输出   动作编号 action  ·  目标槽 cast", 21, TEAL, True, "middle")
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
    parser.add_argument("--png", action="store_true", help="also render GitHub mobile images with Chromium")
    args = parser.parse_args()
    if args.png and args.check:
        parser.error("--check is read-only and cannot be combined with --png")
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
    graphs = [("system", system_overview()), ("decision", decision()), ("network", network()),
              ("pipeline", pipeline()), ("specializations", forest(studies)), ("distribution", ranges(rows))]
    for name, svg in graphs:
        path = OUT / (name + ".svg")
        if args.check:
            if path.read_bytes() != svg.encode("utf-8"):
                raise SystemExit(f"Figure differs: {name}")
        else:
            path.write_bytes(svg.encode("utf-8"))
    if args.png:
        write_pngs(graphs)
    print(f"Verified 624 individual scenarios, 26 specialization means and {len(graphs)} figures.")


if __name__ == "__main__":
    main()
