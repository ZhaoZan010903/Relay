# Relay Gen 3 · 数据口径

[首页](../README.md) · [模型索引](../index.json) · [验收代码](../evolution/second/scores.py)

## 正式盲测

第三代的 648 个盲测场景对应本仓库中锁定的 27 份策略。按发布前确定的标准，43 个场景具备正式检验条件，其中 12 个通过，31 个未通过。其余 605 个场景仅作描述性分析。

[完整报告](Relay-Gen3.md) · [专精汇总](Relay-Gen3.csv) · [逐场数据](blind.csv) · [机制诊断](Relay-Gen3-Mechanics.md)

| 评估项 | 设计 |
|---|---|
| 个人输出 | 26 个专精 × 24 个场景，按个人 DPS 计分 |
| 增辉唤魔师 | 1 个专精 × 24 个场景，单独统计固定五人队总 DPS |
| 配置 | 每专精未见天赋、未见装备、二者均新、低装等各 6 组 |
| 对照 | 相同人物、场景、随机种子，比较两组平均 DPS 的比值减 1 |

正式检验要求每场景设置 3 批，每批至少 200 对，计划检验功效至少 90%。三批均值均需高于原版，整体相对提升至少 0.5%，且配对差的单侧下界经 648 场景多重校正后仍大于 0。样本不足的变化只作探索性描述。独立复测不并入主面板。

## 复算论文表 4

在仓库根目录执行以下命令。只使用 Python 标准库，读取 `results/blind.csv` 的 648 行场景汇总，不启动仿真器。Windows 用户可将两行 `PY` 分隔符之间的 Python 代码另存为 `reproduce.py` 后执行 `py -3 reproduce.py`。

```bash
python3 - <<'PY'
import csv
from collections import Counter
from statistics import fmean

with open("results/blind.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == len({(r["spec"], r["case"]) for r in rows}) == 648
assert set(Counter(r["spec"] for r in rows).values()) == {24}
for r in rows:
    r["gain"] = 100 * (float(r["relay_dps"]) / float(r["native_dps"]) - 1)
    assert abs(r["gain"] - float(r["gain_pct"])) < 1e-6

def summarize(label, group):
    gains = [r["gain"] for r in group]
    pairs = sum(int(r["pairs"]) for r in group)
    below = sum(g < 0 for g in gains)
    print(f"{label:<10} {len(group):>4} {pairs:>8} {fmean(gains):>+8.3f}% {below:>5}")

individual = [r for r in rows if r["metric"] == "actor_dps"]
team = [r for r in rows if r["metric"] == "raid_dps"]
print("group      cases    pairs     mean   below")
for kind in ("talent", "gear", "joint", "low"):
    summarize(kind, [r for r in individual if r["kind"] == kind])
summarize("individual", individual)
summarize("team", team)
status = Counter((r["formal"], r["passed"]) for r in rows)
print("pass", status["1", "1"], "fail", status["1", "0"], "unrated", status["0", ""])
PY
```

参考输出保留三位小数。`pairs` 为对照组与策略组的配对数量，`below` 为相对变化小于 0 的场景数。

```text
group      cases    pairs     mean   below
talent      156    94857   -0.600%   101
gear        156    80910   -0.600%    95
joint       156   108003   -0.957%   107
low         156   101784   -0.813%   106
individual  624   385554   -0.742%   409
team         24     7446   -0.305%    17
pass 12 fail 31 unrated 605
```

- `talent`、`gear`、`joint`、`low` 依次代表未见天赋、未见装备、两者同时未见、低装等外推。前四行仅对个人 DPS 分组。
- `individual` 汇总 26 个专精。`team` 只包含增辉唤魔师的固定五人队结果。每个场景以两组均值之比计算相对变化，各场景等权。
- `pass`、`fail`、`unrated` 分别表示正式通过、正式未通过和未达到正式检验条件。结果表中的空值保留为未评定。
- 公开数据允许重算上述均值、数量及已记录的检验结论分布。重算每场的配对方差、单侧下界和检验功效还需要逐种子数据及开发集方差，现有汇总表不含这些原始数据。

## 图表复核

`python3 docs/render_figures.py --check` 从场景的两列平均 DPS 重算相对变化，核对 26 个个人计分专精的均值，随后逐字节核对六张 SVG。去掉 `--check` 可使用 Python 标准库重新生成矢量图。

首页采用 PNG，保留对应的 SVG 源图。执行 `sha256sum -c results/SHA256SUMS` 可校验发布的两种格式。若需重新导出 PNG，请在已安装 Python Playwright、Chromium 和 Noto Sans CJK SC 字体的环境中执行 `python3 docs/render_figures.py --png`。浏览器和字体版本会影响 PNG 的像素与文件摘要。

- [图 1](../docs/system.svg) 标示完整系统设计与第三代策略的边界。虚线框中的模块未参与实验。
- [图 2](../docs/decision.svg) 描述单步决策流程。
- [图 3](../docs/network.svg) 从 27 份权重中的 `v1.rly` 与 `v2.head` 读取层宽、动作数、残差格式和目标标记。`network_shapes()` 依据各文件的实际布局统计参数，并对照文件长度验证。
- [图 4](../docs/pipeline.svg) 说明外部模拟、训练、开发集选模、封存与评估的关系。
- [图 5](../docs/distribution.svg) 在每个配置分组中分别计算第 10、50、90 百分位，使用线性插值。它显示的是不同场景的离散程度。
- [图 6](../docs/specializations.svg) 逐专精汇总 24 个场景。区间上下限直接取自 [Relay-Gen3.csv](Relay-Gen3.csv)，只反映固定场景下的模拟抽样误差。脚本验证文件一致性，不从聚合表重新估计区间。
- 场景内的方差使用配对均值之比的一阶近似。若场景内有 `n` 对模拟，令 `r = mean(Relay) / mean(APL)`，以 `Var(Relay − r × APL) / (n × mean(APL)²)` 估计该比值的方差。跨场景等权平均后，按各场景方差之和除以场景数的平方估计均值方差。计算细节见 [scores.py](../evolution/second/scores.py)。

## 数学公式

首页式（1）至（6）对应同一份 [LaTeX 源文件](../docs/equations.tex)。文件可单独编译。README 使用预先排版的 PNG，读者端无需数学渲染器。源文件、[排版脚本](../docs/render_equations.py)和六张公式图均由 `results/SHA256SUMS` 校验。

重新排版时，在已安装 Python Playwright 与 Chromium 的环境中，下载 [MathJax 3.2.2 的 tex-svg-full.js](https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg-full.js) 并传入其本地路径。脚本先核对文件摘要，再从 LaTeX 源码读取各式及编号。不同 Chromium 版本的栅格化结果可能略有差异。

```bash
python3 docs/render_equations.py /path/to/tex-svg-full.js
```

## 数据文件

| 文件 | 一行代表什么 |
|---|---|
| [blind.csv](blind.csv) | 一个专精在一个盲测场景下的配对结果，包含原版与模型 DPS、相对变化百分比、检验资格和结论 |
| [Relay-Gen3.csv](Relay-Gen3.csv) | 一个专精的训练量、盲测成绩、分组表现和验收统计 |
| [training.csv](training.csv) | 一个专精的训练配置、模拟对局、DAgger 查询对局与有效标签、搜索代数、采纳次数、输入宽度和模型选择 |
| [training-source.json](training-source.json) | 云端执行的训练文件及各自的 SHA-256 |
| [latency.csv](latency.csv) | 一个专精的 C++ 单步推理耗时分位数，最后一行为合并分位数 |
| [shaman-pairs.csv](shaman-pairs.csv) | 一个场景及一个随机种子下的原生与模型 DPS |
| [shaman-run.json](shaman-run.json) | 专项对照使用的角色和外部引擎标识 |

`train_fights` 含训练期的采样、原生对照和候选评估。子项 `dagger_fights` 不重复累加。`accepted` 只统计进化阶段采纳候选的次数，与最终开发集选择是两个步骤。`retained=1` 表示正式提交沿用上轮的同一份权重。

## 增强萨满专项对照

独立诊断使用训练人物 `train_000`，使用固定 150 秒战斗、50 ms 模拟延迟。四组场景各 256 对，种子从 181035000001 到 181035000256，在不同场景复用。动态场景保持主目标，第 30 秒增加 2 个目标，第 90 秒增加 4 个目标，两波均持续 30 秒。

运行 `python3 compare_example.py`，按场景分别计算 `mean(relay_dps) / mean(apl_dps) - 1`。原版 APL 的部分逻辑可以引用预设增援信息，模型输入没有未来事件表。此处只报告该组对照，无法单独归因到某项技能，也不能据此判断某专精整体优劣。

**表 S1　风暴使者增强萨满的固定时长对照**  
平均装等 339，关闭嗜血和战斗药水。此训练人物的结果单独统计，不进入主盲测。

| 目标数量 | 配对数 | 原版平均 DPS | Relay 平均 DPS | 相对变化 |
|---|---:|---:|---:|---:|
| 1 | 256 | 227,274 | 227,385 | +0.05% |
| 3 | 256 | 464,901 | 450,831 | −3.03% |
| 5 | 256 | 722,124 | 697,033 | −3.47% |
| 1 → 3 → 1 → 5 → 1 | 256 | 345,273 | 335,273 | −2.90% |

## 封存后的导出

拥有对应完整实验目录的维护者可运行以下命令。它要求主盲测完成且本地校验通过，检查协议、锁定清单和 27 个模型文件，再按场景导出汇总。训练数据、随机种子、云端控制目录和原始战斗轨迹不随正式盲测表发布。

```bash
python3 export_blind.py /path/to/campaign02 --out local-blind.csv
```

`formal=1` 表示具有正式检验资格。此时 `passed=1` 表示通过，`passed=0` 表示未通过。`formal=0` 时 `passed` 留空。脚本只新建文件，不覆盖已有成绩表，也不会联网。

## 本地校验

在仓库根目录执行 `sha256sum -c results/SHA256SUMS`。清单覆盖当前版本的权重、接口文件、样本和数据表，便于检查传输中的文件变化。
