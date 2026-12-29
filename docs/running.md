# Relay Gen 3 运行与接入手册

[论文首页](../README.md) · [训练说明](training.md) · [二进制格式](../evolution/second/inference/README.md) · [评测复算](../results/README.md)

## 1　运行环境

仓库包含 27 份策略文件、216 个推理样本以及一份含教师标签的训练样本。所有相对路径均以仓库根目录为起点。该目录同时包含 `CMakeLists.txt`、`index.json`、`actors/` 和 `examples/`。

| 任务 | 最小依赖 | 程序或数据 |
|---|---|---|
| 重算盲测表、增强萨满整场对照 | Python 标准库 | [逐场汇总](../results/blind.csv)、[配对数据](../results/shaman-pairs.csv) |
| 单步推理、合法性测试 | CMake 3.21+、C++20 编译器和构建工具 | `relay_demo`、CTest |
| 查看候选分数、测量延迟 | 上述 C++ 构建及 Python 3.10+ | `inspect_relay.py` 调用 `relay_replay` |
| 比较 C++ 与 PyTorch 结果 | 上述构建及 Python 3.12 训练环境 | `verify_examples.py` |
| 执行 4 步监督更新 | Python 3.12 训练环境 | `train_example.py` 直接读取权重与 `.npz` |
| 重新生成完整战斗轨迹 | 独立仿真环境、角色配置与桥接构建 | [完整实验前置条件](training.md#完整实验前置条件) |

本次验证环境为 Linux x86-64、GCC 13.3、CMake 3.28.3、Ninja 1.11.1、Python 3.12.3、NumPy 1.26.4、SciPy 1.15.3、PyTorch 2.7.1 CPU 版。离线样本流程不申请 Colab 资源。

## 2　获取与编译

### 2.1　获取文件

```bash
git clone https://github.com/ZhaoZan010903/Relay.git
cd Relay
```

也可使用 [GitHub 的 ZIP 压缩包](https://github.com/ZhaoZan010903/Relay/archive/refs/heads/main.zip)。解压后进入包含 `CMakeLists.txt` 的目录。Windows 用户可在 WSL 中执行 Linux 命令，或按 2.3 节进行原生 C++ 回放。

### 2.2　Linux 或 WSL

以下构建使用 Ninja 单配置生成器。设置单个编译任务可限制内存占用。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
```

参考输出节选

```text
-- Verified 27 Relay model bundles
100% tests passed, 0 tests failed out of 27
```

配置阶段读取 [index.json](../index.json)，对每个专精的模型包、样本和字段定义计算 SHA-256，并解包权重。编译阶段生成 `build/relay_demo` 和 `build/relay_replay`。CTest 逐专精检查动作及目标合法性，并验证空掩码、错误维度和非有限数值等异常输入会被拒绝。

| 生成的文件 | 作用 |
|---|---|
| `build/models/<专精>/v1.rly` | 冻结的基础策略 |
| `build/models/<专精>/v2.head` | 与该基础策略配套的残差参数。实际格式由 `head_format` 确定 |
| `build/relay_demo` | 读取样本与动作名，输出六列可读文本 |
| `build/relay_replay` | 从标准输入读取二进制帧，返回动作、分数、计时和目标信息 |

### 2.3　Windows 原生 C++ 回放

下列命令依据 [CMake 配置](../CMakeLists.txt)给出，尚未在 Windows 原生环境实测。使用安装了 C++ 桌面开发工具的 Visual Studio 2022 和 CMake，在仓库根目录打开 PowerShell。多配置构建的程序位于 `Release`，解包权重仍在 `models`。

```powershell
cmake -S . -B build-win -G "Visual Studio 17 2022" -A x64
cmake --build build-win --config Release --parallel 1
ctest --test-dir build-win -C Release --output-on-failure
$spec = "shaman_enhancement"
.\build-win\Release\relay_demo.exe ".\build-win\models\$spec" ".\examples\$spec.frame" ".\schema\$spec.txt"
```

下文中 `inspect_relay.py` 和 `verify_examples.py` 使用二进制标准流，按 Linux 单配置目录组织可执行文件与模型。复现这两项时请使用 2.2 节的 Linux 构建布局。

## 3　读取单步结果

```bash
spec=shaman_enhancement
./build/relay_demo "build/models/$spec" "examples/$spec.frame" "schema/$spec.txt"
python3 inspect_relay.py --spec "$spec" --row 2
```

第一个程序打印 8 个独立样本。第二个程序按合法动作分数从高到低输出第 2 号样本，`>` 标记最终选择。

```text
shaman_enhancement  frame=2  t=94.537s  targets=1  legal=4
maelstrom_weapon = 10
>  8  lightning_bolt              3.582
   7  lava_lash                  -2.538
   0  wait                      -11.498
   3  chain_lightning           -12.482
action=8 (lightning_bolt)  target_slot=0
```

该帧的 `legal_mask` 为 `0x189`，置位编号为 0、3、7、8。动作 8 得分最高，`target_mask[8] = 1` 仅允许目标槽 0，因此返回 `(8, 0)`。动作 0 是等待，目标位图为 0。相同专精的第 4 号样本返回 `(1, -1)`，对应无需敌方目标的生腾。

### 3.1　切换专精

以敏锐潜行者为例，模型目录、样本文件和动作字典必须同时切换。样本编号范围为 0 至 7。完整专精名可从 `actors/*.relay` 的文件名获取。

```bash
spec=rogue_subtlety
./build/relay_demo "build/models/$spec" "examples/$spec.frame" "schema/$spec.txt"
python3 inspect_relay.py --spec "$spec" --row 0
ctest --test-dir build -V -R '^rogue_subtlety$'
```

`schema/<专精>.txt` 按动作编号排列，编号从 0 开始。动作 ID 仅在当前专精内有效。例如增强萨满的状态宽度为 467、动作数为 24，敏锐潜行者分别为 256 和 22。

### 3.2　测量推理耗时

```bash
python3 inspect_relay.py --bench > build/latency-local.csv
tail -1 build/latency-local.csv
```

输出列为 `spec,calls,p50_us,p95_us,p99_us`。末行 `all` 合并 27,648 次调用后计算分位数，单位为微秒。比较不同机器时应保留处理器、编译器、优化级别、运行负载与预热方式。参考数据见 [latency.csv](../results/latency.csv)。

### 3.3　读取每个目标的分数

示例读取[野性德鲁伊样本](../examples/druid_feral.frame)的第一帧。`relay_replay` 以二进制输出每个动作的分数和 8 个目标槽的分数。代码仅打印所选动作允许的槽位。请先按第 2.2 节完成构建，随后在仓库根目录运行。

```python
from pathlib import Path
import struct
import subprocess

models = Path("build/models/druid_feral")
raw = Path("examples/druid_feral.frame").read_bytes()
assert raw[:8] == b"RLYFRM03"
configs, width, actions, config_size, schema_id, rows = struct.unpack_from("<6I", raw, 8)
assert configs == 1 and rows > 0

# 跳过文件头、角色配置、动作掩码及 x、z、history、m。
first = 32 + 4 * config_size
offset = first + 8 + 4 * (width + 256 + 96 + 128)
*targets, current = struct.unpack_from("<64Bi", raw, offset)

output = subprocess.check_output(
    ["build/relay_replay", models / "v1.rly", models / "v2.head"], input=raw
)
layout = struct.Struct(f"<If{actions}fqi{8 * actions}f")
assert len(output) == rows * layout.size
action, value, *fields = layout.unpack_from(output)
cast = fields[actions + 1]  # 动作分数之后依次是耗时、目标槽、目标分数
target_logits = fields[actions + 2:]

print(f"action={action} current={current} cast={cast}")
for slot in range(8):
    if targets[action] & (1 << slot):
        print(slot, f"{target_logits[8 * action + slot]:.3f}")
```

```text
action=11 current=0 cast=2
0 -3.631
1 -0.302
2 -0.143
```

槽 2 的分数最高。`current` 表示施法前的主目标，`cast` 表示此次施法指向的敌人。动作 11 是割裂，不执行切换主目标。C++ 调用方可直接读取 `Decision::target_logits`，无需解析二进制流。

## 4　接入 C++20 应用

`relay_apl` 是 [CMake 接口库](../CMakeLists.txt)。调用方链接该目标即可继承头文件路径、C++20 与浮点编译选项。已有工程可将本仓库放入 `third_party/Relay`，在创建应用目标 `my_app` 后添加

```cmake
add_subdirectory(third_party/Relay)
target_link_libraries(my_app PRIVATE relay_apl)
```

使用该布局时，默认解包目录为宿主构建目录内的 `third_party/Relay/models/<专精>`。加载时传入解包后的两个参数文件、配置向量和 `schema_id`。相同配置可复用一个策略实例。以下封装以一个已经编码的决策帧为输入。

```cpp
#include "evolution/second/inference/policy.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <string>

struct Observation {
    std::span<const float> x;
    std::array<float, 256> z{};
    std::array<float, 96> history{};
    std::uint64_t legal_mask{};
    std::array<float, 128> m{};
    std::array<std::uint8_t, 64> target_mask{};
    int current = -1;
};

class Agent {
    relay::apl::Policy policy;
public:
    Agent(const std::string& dir, std::span<const float> config,
          std::uint32_t schema_id)
        : policy(dir + "/v1.rly", dir + "/v2.head", config, schema_id) {}

    relay::apl::Decision decide(const Observation& s) const {
        return policy.choose(s.x, s.z, s.history, s.legal_mask,
                             s.m, s.target_mask, s.current);
    }
};
```

`x` 是非持有型视图，调用结束前底层数组必须有效。`Observation` 中的零初始化只负责分配初始存储。调用前必须写入真实观测和非空合法动作集合。完整文件读取逻辑见 [demo.cpp](../evolution/second/inference/demo.cpp)。

### 4.1　输入约束

| 数据 | 编码要求 |
|---|---|
| `config` | 656 个 `float`，按 [static.json](../static.json) 排列。换装、换天赋后按新配置重新构造 `Agent`。 |
| `schema_id`、`x` | 从同一份 `schema/<专精>.json` 读取模式标识与字段顺序。按原始单位填入有限数值，权重已包含缩放参数。 |
| `z`、`m` | `z` 中时间用秒。`m` 为 0 至 1 的归一化值，前 80 列按 8 个目标、每目标 10 项排列。 |
| `history` | 12 行，每行 8 项。依次为动作号、时间间隔、两种资源比例、嗜血余时、公共冷却余时、目标数、有效位。最新行在前，空行全零。 |
| `legal_mask` | 第 `i` 位为 1 时动作 `i` 可用。超出该专精动作范围的位为 0。 |
| `target_mask` | 第 `i` 个字节是动作 `i` 的合法目标集合。低位到高位对应槽 0–7。等待、不可选动作和无敌方目标的动作填 0。 |
| `current` | 主目标在当前敌人列表中的槽号。未知时为 −1。列表变化后须同步更新 `z`、`m`、目标位图和槽号。 |

### 4.2　返回值与状态推进

| `Decision` 字段 | 使用方式 |
|---|---|
| `action` | 按当前专精的动作字典解析。 |
| `cast` | 在本帧的敌人列表中解析施法目标，先检查是否为 −1。 |
| `logits[i]` | 动作 `i` 的分数。仅在合法动作集合中比较。 |
| `target_logits[8*i+j]` | 动作 `i` 对目标槽 `j` 的分数，仅在对应目标位图内读取。 |
| `value` | 训练时的辅助价值估计，单位与 DPS 不同。 |

模拟器执行返回的动作后，调用方更新真实的资源消耗、冷却、增益及敌人列表，记录本次自主决策，再组装下一帧。若动作只是对副目标施法，主目标保持不变。跨战斗清空历史。策略内部不回写外部状态。

## 5　训练与一致性检验

以下命令在 Linux 的仓库根目录执行。已有匹配的 Python 环境时可直接执行最后两条命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_examples.py
python train_example.py
```

参考输出

```text
Verified 27 training files and 216 action/target pairs for 27 specs.
shaman_enhancement  teacher_frames=48  updates=4  loss=0.0648  weights_changed=yes
```

`verify_examples.py` 逐条比较动作和目标，并核对 [27 个训练文件的摘要](../results/training-source.json)。`train_example.py` 使用增强萨满的 48 条教师记录，随机种子 17，批量大小 32，在 CPU 上进行 4 步监督更新。参数仅在内存中修改，损失末位可能因环境而异。

`.frame` 文件只提供观测。训练示例另用 [shaman_bc.npz](../examples/shaman_bc.npz) 中的动作和目标标签。PPO 还需要在同一环境中重新采集配对轨迹。仿真引擎及完整实验目录的要求见[训练说明](training.md)。

## 6　运行诊断

| 现象 | 核查项 |
|---|---|
| `SHA-256 mismatch` | 在仓库根目录运行 `sha256sum -c results/SHA256SUMS`。核对模型、字段定义、样本及索引是否来自同一提交。 |
| `schema mismatch` 或 `Wrong example schema` | 使用同一专精名选择权重、样本及字典。重新运行 CMake 配置以解包匹配的参数。 |
| `incompatible Relay policy or observation` | 检查配置宽度、模式标识、浮点数、合法动作集合、目标掩码及历史有效位。 |
| 找不到 `relay_replay` | 先完成编译。若单配置构建目录名为 `out-local`，执行 `python3 inspect_relay.py --build out-local`。 |
| 动作已有输出，但无整场 DPS | 单步推理只返回决策。运行 `python3 compare_example.py` 可复算已保存的整场对照。新角色需在仿真器中推进完整战斗。 |
