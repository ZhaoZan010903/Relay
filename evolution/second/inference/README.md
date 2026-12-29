# Relay · 第三轮离线决策包

每个专精对应一个固定的 `.relay` 文件。封装内的 `v1.rly` 是冻结的先验，`v2.head` 是同一策略的分数修正与辅助价值，沿用原文件名。两部分由校验值绑定。每次决策产生一个动作编号和对应的目标槽位。`index.json` 列出各专精的头格式与目标分支启用状态。沿用上一轮封存策略的专精可直接运行旧头。`dry` 为 true 时仅供接口演练。增辉按固定五人队伍的总输出计分。

## 确认模型来源

在 `index.json` 的 `models` 下按专精查找。每个专精只发布开发集冻结的一个策略。若 `unchanged_from_parent` 为真，表示本轮保留了上轮的同一份参数。本仓库的 `parts` 可以核对两份参数，`files` 给出权重封装、示例帧和各模式定义文件的 SHA-256。

`direct_skills` 列出可使用直接定向分支的技能，实际可选范围仍按当前帧的合法目标掩码确定。空列表说明该策略不单独为多个合法敌人打分。技能仍能命中主目标，也可以通过显式动作切换主目标。该文件不代表策略已经达到伤害验收标准，正式验收见同一协议的复核报告。

## 本地回放

在仓库根目录使用 CMake 3.21 或更高版本、构建工具（如 Ninja 或 Make）及支持 C++20 的小端编译环境。无需 Python、显卡、游戏客户端或联网。执行以下命令。

```sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 2
ctest --test-dir build -C Release --output-on-failure
```

配置时逐项核对文件摘要并将对应的权重解包到 `build/models/<专精>`。每个 CTest 用例检查错版协议、空掩码、超出范围的动作和目标、截断输入、无效历史和非有限数值，并逐一验证每个合法动作及其每个合法目标。单独查看敏锐潜行者的演练输出可以执行以下命令。

```sh
ctest --test-dir build -C Release -V -R '^rogue_subtlety$'
```

回放的六列依次为专精、样本号、动作编号、动作名、合法动作数和施法目标槽。槽位从 0 开始，−1 表示没有可选的敌方目标。样本取自训练回放库的真实状态，经过抽样，无需连续。每条都自带之前的历史。样本不含下一步标签、教师分数、奖励、种子和战斗结束时间。这些回放只验证接口，不评价 DPS。

运行 `python3 inspect_relay.py --spec shaman_enhancement --row 2` 可打印这一步所有合法动作的得分。

## 嵌入 C++20

使用本包的 CMake 接口库 `relay_apl`，保持浮点收缩关闭，不开 fast-math。`Policy` 在每次更换人物配置时构造一次。调用 `choose` 不分配推理缓存以外的持久状态，也不需要每帧读盘。

```cpp
#include "evolution/second/inference/policy.hpp"

relay::apl::Policy policy(v1_path, v2_path, config, schema_id);
const auto result = policy.choose(x, z, history, legal_mask, m, target_mask, current);
const auto id = result.action;
const auto slot = result.cast;
```

- 以 `schema/<专精>.json` 和 `static.json` 的原始顺序构造 `x` 与 656 维配置向量，不要二次标准化。C++ 权重已经内置训练时的缩放系数。
- `z` 固定 256 个 float。见 `mechanics.md`。`history` 是最近 12 次有自由选择的动作，最新在前，早于战斗起点的行清零。每行 8 个 float，依次为动作 ID、距上次选择的秒数、前两项资源比例、嗜血剩余、GCD 剩余、目标数和有效位。
- `m` 固定 128 个 float，直接使用归一到 0～1 的值。见 `mechanics-m.md` 和每专精的 `schema/<专精>.m.json`。前 80 列按存活敌人列表顺序每目标 10 列。与 `z`、目标位图、当前目标槽对齐。字段名中的 `target_1` 对应零号槽。
- `legal_mask` 用 uint64 的第 i 位表示编号 i 当前可选，编号从 0 开始。状态和约束必须来自同一决策点。贪心时动作分数相同取最小合法编号，空集合报错。`value` 是辅助价值估计，不能直接换算为 DPS。
- `target_mask` 是 64 个 uint8，每个动作一个字节，低位到高位依次对应槽 0～7。等待、不可选动作和无需敌方指向的动作必须填 0。`current` 是当前主目标槽，未知为 −1。选中技能后比较其合法目标分数，同分优先当前目标，其次取最小合法槽。旧头和未训练的技能行始终采用这一默认目标。
- `result.cast` 给出选中槽。技能可直接对副目标施放，保留主目标。只有单独的 `target_N` 操作会切换主目标，且对应唯一目的地。每次都要按当帧列表解析槽位，增援退场后槽号可能复用。`result.target_logits[id * 8 + slot]` 是该动作对对应槽的分数，非法槽位为 −1e9，非定向动作不读取该数组。
- 本包消费 SimC 仿真桥已编码的观测。固定步骤与合法性由仿真器处理，不含完整仿真引擎。新人物的端到端仿真另需外部引擎和完整实验目录，详见[运行边界](../../../docs/training.md)。

## 输入帧格式

`examples/*.frame` 以 8 个 ASCII 字节 `RLYFRM03` 开头。接着 5 个小端 uint32 依次为配置个数（样包为 1）、x 的宽度、动作数、配置宽度和 schema ID。每组配置先写一个 uint32 帧数和一组 float32 配置，再顺序写入以下无填充字段。

| 字段 | 小端类型 |
| --- | --- |
| 动作位图 | uint64 |
| x | float32[状态宽度] |
| z | float32[256] |
| history | float32[12][8] |
| m | float32[128] |
| 目标位图 | uint8[64] |
| 当前目标槽 | int32 |

旧版无文件标识的帧只能与旧头一起使用，回放时保留原来五列输出。新帧不含教师动作、教师目标、实体号、后验分数或未来波次。工程内用 `python -m evolution.second.inference.kit 已结束的任务目录` 生成并验证此包。
