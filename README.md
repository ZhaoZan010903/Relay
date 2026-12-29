# Relay  /  Gen 3

**给定这一帧的战斗状态，下一步用什么技能，打哪个目标？**

Relay 是一个面向魔兽世界战斗模拟的离线决策模型。27 个 DPS 专精各有一份策略。提供 C++20 推理、PyTorch 训练源码、预训练权重和可复核的样本。用 CPU 就能跑通下面的例子。

[快速运行](#快速运行) · [读懂决策](#读懂决策) · [训练流程](#训练流程) · [实测结果](#实测结果) · [C++ 接口](evolution/second/inference/README.md) · [使用许可](LICENSE)

![增强萨满第 2 号样本。94.537 秒，漩涡武器 10 层，4 个动作可选，闪电箭获最高分 3.582](docs/decision.svg)

上图来自仓库里的[增强萨满样本](examples/shaman_enhancement.frame)。第 94.537 秒，场上有 1 个目标，漩涡武器已经叠到 10 层。模型在四个合法动作中选择了**闪电箭**。分数只用于比较同一帧的动作，不能换算成概率或伤害。

## 快速运行

下载 ZIP 后先解压，在含有 `CMakeLists.txt` 的 `Relay` 目录中打开终端。准备 CMake 3.21+、Ninja 和支持 C++20 的编译器。下列步骤在 Linux x86-64 上验证过。推理不需要 SimC、游戏客户端、Python 或 GPU。

```bash
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

回放增强萨满的 8 条样本。替换 `spec` 即可切换到[其他专精](actors/)。

```bash
spec=shaman_enhancement
./build/relay_demo "build/models/$spec" "examples/$spec.frame" "schema/$spec.txt"
```

[跨语言核验](verify_examples.py)中，C++ 与 PyTorch 对 216 条样本给出了相同的动作和目标。下方第 2 号样本对应首页图。编号从 0 开始，每条样本都带有自己的历史记录，行与行之间不一定连续。

| 专精 | 样本号 | 动作 ID | 动作名 | 合法动作数 | 目标槽 |
|---|---:|---:|---|---:|---:|
| shaman_enhancement | 2 | 8 | lightning_bolt | 4 | 0 |

想看其余三个动作的分数，运行 `python3 inspect_relay.py --spec shaman_enhancement --row 2`。该脚本只用 Python 标准库和刚构建的 C++ 程序。

## 读懂决策

一次调用只运行当前专精的策略。冻结的基础网络给出初始分数，残差网络根据角色配置、战斗状态和历史调整分数。模型先选合法动作，再从该动作可用的目标中选一个。

```cpp
#include "evolution/second/inference/policy.hpp"

// 载入一次。角色配置改变时重新构造。
relay::apl::Policy policy(base_path, head_path, config, schema_id);

// 每个决策点调用。所有动态数组和掩码必须对应同一帧。
const auto decision = policy.choose(x, z, history, legal_mask, m, target_mask, current);
const auto action_id = decision.action;
const auto target_slot = decision.cast;
```

| 输入 | 形状 | 由调用方提供 |
|---|---|---|
| [config](static.json) | 656 | 天赋、四项副属性、装备与特效，按配置编码一次 |
| [x](schema/) | 256–512 | 按专精定义排列的角色和技能状态 |
| [z](mechanics.md) | 256 | 资源变化、冷却、施法和持续伤害读数 |
| history | 12 × 8 | 最近 12 次自由决策，最新在前，缺失行补零 |
| [m](mechanics-m.md) | 128 | 专精特有机制与最多 8 个目标的状态 |
| legal_mask、target_mask、current | 64 位、64 字节、整数 | 可选动作、每个动作可用的敌人、当前主目标槽 |

动作 ID 只在对应专精内有效。目标槽 `0` 指当帧列表第一位，`-1` 表示无需敌方目标。调用方负责提供状态和合法性约束，模型不读取游戏内存，也不执行键鼠操作。

**接入自己的程序**　先读[完整可编译示例](evolution/second/inference/demo.cpp)，再按[输入布局和约束](evolution/second/inference/README.md)构造数据。仓库不包含 SimulationCraft 引擎或游戏数据库，原始角色导出文本不能直接传给 `choose()`。

## 训练流程

| 阶段 | 如何更新策略 | 代码入口 |
|---|---|---|
| 采样 | 在装备、天赋和目标数量之间做配对对照，用 LHS 和 Sobol 扩展组合 | [sampling](evolution/second/sampling/) |
| 模仿学习 | 用 SimC 的技能优先级列表（APL）产生动作示范 | [batch.py](evolution/second/learner/batch.py) |
| DAgger | 让模型自主行动，再向教师查询模型实际到达的状态 | [training.py](evolution/second/training.py) |
| PPO | 在相同随机种子下比较探索策略和贪心策略，用整场收益更新动作与目标选择 | [train.py](evolution/second/learner/train.py) |
| 进化与筛选 | 扰动、交叉、复测，依据开发集锁定每个专精的提交权重 | [selection.py](evolution/second/selection.py) |

用 48 条增强萨满训练样本在 CPU 上完成 4 次监督更新。示例只在内存里修改参数，原始权重保持不变。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_example.py
```

[训练和复现说明](docs/training.md) 列出了数据来源、完整仿真的外部依赖，以及如何区分示例训练与正式训练。

## 实测结果

| 第三代训练记录 | 数量 |
|---|---:|
| 角色配置 | 1,872 |
| 训练阶段模拟对局，含采样、对照和筛选 | 3,182,984 |
| 有效 DAgger 标签 | 363,226 |
| 开发集场景 | 324 |

本轮锁定了 **27 份策略**。23 份使用本轮参数，4 份保留上一轮参数。13 个专精有技能启用了多目标打分。每个专精的训练量、动作数和权重来源见[训练统计](results/training.csv)和[模型索引](index.json)。

### 27 个专精在盲测中的表现

每个专精固定 24 个新场景，覆盖未见天赋、未见装备、两者同时变化和低装等。以下结果对场景等权取平均，基准为同场景、同随机种子的 SimC 原版策略。

| 计分口径 | 场景数 | 相对原版 |
|---|---:|---:|
| 26 个专精的个人 DPS | 624 | −0.74% |
| 增辉唤魔师所在固定五人队的总 DPS | 24 | −0.30% |

648 个场景中，43 个满足正式检验条件，其中 12 个通过。其余 605 个场景仅报告观测值。

[完整报告](results/Relay-Gen3.md) · [按专精查看](results/Relay-Gen3.csv) · [逐场数据](results/blind.csv) · [机制诊断](results/Relay-Gen3-Mechanics.md)

### 一次决策要多久？

在一台 Intel Xeon 2.20 GHz Linux 主机上，单线程预热后测量 27,648 次 C++ `choose()` 调用。P50 为 **27.820 μs**，P95 为 **47.795 μs**。仅计策略计算，未计状态采集、文件读取、网络或游戏响应。[逐专精计时](results/latency.csv)

### 同一名增强萨，换一组目标会怎样？

风暴使者，装等 339，每场 150 秒，模拟延迟 50 ms，关闭嗜血与战斗药水。每种场景使用 256 对相同种子。动态场景每 30 秒切换一次目标数量。

| 目标数 | 原版 APL 平均 DPS | Relay 平均 DPS | 相对变化 |
|---|---:|---:|---:|
| 1 | 227,274 | 227,385 | +0.05% |
| 3 | 464,901 | 450,831 | −3.03% |
| 5 | 722,124 | 697,033 | −3.47% |
| 1 → 3 → 1 → 5 → 1 | 345,273 | 335,273 | −2.90% |

这名角色来自训练集。单体接近持平，多目标还有差距。用 `python3 compare_example.py` 可从[逐场记录](results/shaman-pairs.csv)复算表格。**这组数据不代表全专精盲测成绩。**

[盲测记录与统计口径](results/README.md) · [测量本机延迟](docs/training.md#推理计时) · [模型结构](evolution/second/learner/README.md)

## 使用许可

Relay 的原创源码、权重、示例及文档按[个人非商业使用许可](LICENSE)提供。允许个人免费学习、修改、微调和按许可分享。请保留署名并标明改动。商业用途及组织使用需另行取得书面授权。
