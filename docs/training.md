# Relay Gen 3 训练方法与复现条件

[论文首页](../README.md) · [编译与接入](running.md) · [模型层与损失函数](../evolution/second/learner/README.md) · [完整实验记录](../evolution/second/README.md)

| 目标 | 需要什么 | 可直接运行的入口 |
|---|---|---|
| 选择一个技能与目标 | CMake、Ninja、C++20 编译器 | [relay_demo](../evolution/second/inference/demo.cpp) |
| 查看同一帧所有合法动作的分数 | 构建出的 relay_replay、Python 标准库 | [inspect_relay.py](../inspect_relay.py) |
| 重算增强萨专项对照 | Python 标准库和随附 CSV | [compare_example.py](../compare_example.py) |
| 运行监督训练示例 | Python 3.12、NumPy、PyTorch | [train_example.py](../train_example.py) |
| 自行采集对局并执行完整训练 | 另备外部模拟环境、兼容角色面板与训练起点 | [完整实验前置条件](#完整实验前置条件) |

## 监督更新

按[运行手册](running.md)第 5 节安装 Python 依赖，在仓库根目录执行 `python train_example.py`。示例读取增强萨 `train_000` 的 48 条教师记录，提取合法动作、技能、目标和历史状态，冻结基础网络，运行 4 步 AdamW。运行时不访问网络，不写回正式参数。

```text
shaman_enhancement  teacher_frames=48  updates=4  loss=0.0648  weights_changed=yes
```

这是 CPU 参考输出。不同平台的末位可能变化。示例验证数据能进入训练器、梯度能够更新权重。只在同一批示范上拟合，不能由训练损失推导出实战收益。

**样本格式**　 `examples/*.frame` 只含推理输入。`examples/shaman_bc.npz` 另含教师动作 `a` 和目标 `cast`。训练时重新计算基础策略分数。完整 PPO 还需要由同一版策略和同一组种子采集探索轨迹与贪心整场对照，不能只拿教师数据代替。

## 模型内部

1. 冻结的基础 MLP 读取 `x` 输出初始动作分数。
2. 独立的残差 MLP 编码状态 32 维、合法性与分差 16 维、静态配置 24 维、动态机制 24 维、历史 16 维，合并为 112 维。经过 64 维隐藏层，得到 48 维状态表示。
3. 第三代头将 128 个专精与目标读数投影到同一状态空间。动作分数由基础分和修正量计算。模型只在合法动作中选最大值。
4. 若技能已启用目标评分，比较该技能可选的敌人。没有多目标监督的技能优先当前合法目标，其次取最低可用槽。辅助价值 `value` 用于训练，单位不是 DPS。

示例采用贪心选择。历史由调用方维护，按最新到最旧传入最近 12 次非强制决策。开场清空，移除已离场敌人的槽位，不把下一波增援时间写入当前状态。仿真中的固定准备步骤、动作可用性及部分默认目标由外部环境处理。

## 推理计时

构建 Release 后运行以下命令。结果以 CSV 输出，每行一个专精，最后一行按所有调用合并计算分位数。

```bash
python3 inspect_relay.py --bench
```

[本次测量](../results/latency.csv)使用 Ubuntu 24.04、GCC 13.3、Intel Xeon 2.20 GHz、Linux x86-64。每专精先预热 8 次，再把 8 个样本按顺序重复 128 遍。C++ `steady_clock` 包围单次 `choose()`。P50、P95、P99 采用最近秩法，单位微秒。重复样本有利于缓存命中，实际负载和并发会改变延迟。

## 离线测试

```bash
ctest --test-dir build --output-on-failure
python verify_examples.py
python -m unittest discover -s evolution/second -t . -p 'test_*.py'
```

CTest 为每个专精分别验证权重、输入长度、非有限值、合法动作和目标掩码。`verify_examples.py` 同时检查 27 个训练快照文件和 216 条 C++ 与 PyTorch 预测，逐条比较技能 ID 与目标槽。独立发布目录中依赖外部 DBC、角色面板和引擎副本的 Python 测试将标记为跳过。

## 完整实验前置条件

本仓库发布 Relay 的训练、推理、采样和验证代码，未分发 SimulationCraft 源码树、原生执行文件、角色配置文件、DBC 数据库、云实例或原始大型实验目录。独立仓库支持离线推理与监督训练示例。生成新的整场对局依赖外部仿真环境。

- 外部引擎基于 [SimulationCraft 的固定提交](https://github.com/simulationcraft/simc/tree/852a46667bbc4603f6206cc5b7653189cd84f039)，数据版本 `12.1.7.71586`。本仓库的 [engine_bridge](../engine_bridge/) 和 [bridge](../evolution/second/bridge/) 是 Relay 适配层。原版 SimC 可执行文件没有这套批处理协议。
- [构建脚本](../evolution/second/bridge/build.py)依赖本地固定版本的源码副本、编译对象、历史桥接构建和基准校验值。主要目录包括 `build/relay-simc-src`、`build/rotation-repro`、`build/relay-aligned-v43a`、`build/engine-speed28` 和 `out/benchmark`。输入场景、原始模型和父轮归档还需按[采样说明](../evolution/second/sampling/README.md)及[实验记录](../evolution/second/README.md)准备。下载上游源码本身不能恢复所有历史构建。
- [训练控制器](../evolution/second/controller.py)组织采样、拟合、候选筛选和冻结。训练脚本沿用 `evolution/second` 路径，`v2.head` 是文件名。权重的实际格式以 [index.json](../index.json) 的 `head_format` 为准。
- [云端入口](../evolution/second/run.sh)依赖自备的 Colab CLI、个人授权和计算额度。它会申请资源。无需云端训练时不要运行此入口。报告工具还使用 XlsxWriter、openpyxl、pypdf、Playwright 与浏览器。
- [训练快照清单](../results/training-source.json)保存该轮实际运行的 27 个源码及配置文件的 SHA-256。发布副本另对文档、许可和外部依赖加载时机做了调整。

拥有匹配的外部引擎、`train_000.simc` 和同目录的 `train_000.f32` 后，可用下列命令重跑专项对照。脚本先核对引擎、角色和权重的摘要。不要用不同游戏版本的结果替换同一行记录。

```bash
python compare_example.py --engines /path/to/third-bridge \
  --profile /path/to/shaman_enhancement/train_000.simc > local-pairs.csv
```
