# Relay 第三轮离线仿真桥

> 以下构建命令需要独立的 SimC 工作区和本地实验材料。仅使用预训练模型请参阅[仓库首页](../../../README.md)。

从仓库根目录执行。构建使用本地固定的 SimC 源文件、目标文件、旧引擎校验值和学习器头文件。所有补丁在 `build/third-bridge/` 内的副本上应用。四个 Linux x86-64 可执行文件互相独立。每个 worker 单线程预载 DBC，每个请求派生独立战斗进程，包含一次预热。运行环境要支持本地 `fork`、管道、`prctl` 和 `/proc/self/task`。不需要游戏、网络或 GPU。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
nice -n 12 python3 -m evolution.second.bridge.build
nice -n 12 python3 -m evolution.second.bridge.parity
nice -n 12 python3 -m evolution.second.bridge.scenarios
nice -n 12 python3 -m evolution.second.bridge.warmup
nice -n 12 python3 -m evolution.second.bridge.scoring
nice -n 12 python3 -m evolution.second.bridge.target_checks
nice -n 12 python3 -m evolution.second.bridge.observer --panel out/v3/campaign02/panel
nice -n 12 python3 -m evolution.second.bridge.verify
python3 -m unittest evolution.second.bridge.test_targets
```

单改 `learner/policy.hpp` 可用 `build --only head`，仅改 `runtime.cpp` 或 `targets.inc` 可用 `build --only decision`，连同专精机制文件一起修改时使用 `build --only runtime`。改节点绑定、补丁生成器、接口或 SimC 类型时完整重建。更新二进制后要重开 Pool。审计文件在 `out/v3/bridge/`，每个 worker 的构建记录在 `build/third-bridge/<group>/receipt.json`。

## 示例

```python
from dataclasses import replace
from pathlib import Path
from evolution.second.bridge.engine import DEST, Pool, Task, read

d = Path("out/arena/panel/mage_fire")
job = Task("core", d / "H0-base.simc", 1, 90, 30_852_001_000, 2,
           actor=d / "initial.rly", record="learn",
           width=len(read(d / "schema.json")["features"]))
with Pool(DEST, 1) as pool:
    teacher, actor, labels, takeover = pool.run([
        replace(job, mode="teacher", actor=None, record="full_learn"),
        job,
        replace(job, record="dagger", queries=8),
        replace(job, record="learn", takeover=25, potion=False),
    ])
    wave = pool.call(replace(job, waves=((12,17,3),(45,20,7)), lag_ms=40,
                             lust=35, natural=True))
    print(actor.score, actor.metrics, labels.metrics["labels"])
    print(takeover.metrics[["takeover_time", "prefix_damage", "prefix_calls"]])
    print(wave.metrics[["wave_time", "wave_resources", "wave_damage"]])
```

- `Pool.run` 按输入顺序返回，统计计入 pool.stats。`Pool.call` 可在外部线程中单独使用，按线程缓存 worker；调用方负责限制外部线程总数。部署包中可显式传入二进制所在目录代替 DEST。
- 普通任务沿用 SimC 的整批预热和重置机制。第 i 条正式样本种子为 `base+i`，i 从 1 开始。只有全批次落入冒烟区间 [30.1e9, 31e9) 或训练区间 [34e9, 59e9) 时才允许导出轨迹。其他区间仅允许 summary，客户端与 C++ 各自校验。
- `takeover>0` 时，前缀使用原生 APL，达到指定秒数后的首次选择切换到纯策略。已有状态、前序已发生动作、施法、队列、增益及冷却照常保留，不把示范标签和前缀历史送给模型。off 设置同一切点只启用观测，之后仍走原生路径。teacher 仅支持从零开始。接管任务按种子拆成独立的 count=1 请求，每次全场原生预热，避免上一局的模型后缀影响下一局。第 i 条预热种子为 `base+2*(i-1)`，正式种子再加一。请使用 Task.stride 和 Task.last_seed 分配区间。接管 off 的逐场无钩子对照也应按该预热种子单独调用。客户端逐场校验种子和切点，跨组比较时须逐元素核对 takeover_time、prefix_calls、prefix_damage、prefix_potion_used。
- `potion=None` 采用 SimC 默认，True 允许按 APL 用药，False 关闭药水。自然战前准备仍然保留。由于原有 potion_used 标志在部分专精不能反映用药，另读取已存在的药水冷却并锁存是否曾进入冷却；它表示已使用，不表示药效仍在持续。未提前使用时允许两方接管后用药时刻不同。
- `off` 使用 SimC 原生决策。`teacher` 直接运行原生 APL 并记录可映射标签，无需模型。`pure` 需要同一 schema 的 RLYACT01 先验，可追加 `head=Path(...), static=Path(...)` 加载同校验值的残差头及小端 float32 静态向量。纯策略沿用旧版固定公共步骤，输出动作只能通过当时合法掩码，回退或委派计数非零时拒收。队友逐项按敏锐、狂暴、冰法、兽王顺序加载，团队评分按全目标承伤汇总。
- `targets` 可为 1、2、3、5、8，`seconds` 是 60 至 360 的整数。每个增援波次填写 (起始秒, 持续秒, 增援数)，按时序互不重叠，同屏最多 8 个目标。增援使用原生 adds 事件，生命设为 1e9，以固定存续时间为主。战斗和策略历史不重置。常驻目标保留，不模拟清场脱战、主动脱战潜行或跨战斗存档。
- `lust=None` 保留 SimC 默认，-1 关闭团队嗜血覆盖，非负整数指定覆盖秒数。角色自身技能仍服从原生逻辑。`lag_ms` 固定 queue、GCD、channel、world 四项均值并关闭它们的标准差，职业技能事件延迟与反应机制仍由 SimC 处理。`natural=True` 允许火法、暗牧、吞噬的首个零时刻决策直接进入策略，其他专精忽略。默认保留历史零时刻队列校正，固定潜行或道具步骤不受此开关影响。
- `memory=False` 禁用历史。`extended=False` 跳过扩展技能探测并清零 z 和 m，供同种子无副作用对照。模拟器、策略采样和标签调度使用独立随机流。
- 所有训练、推理和旧 MLP 对照在计算先验前执行同样的时间处理。目标当前血量先四舍五入到 10 个百分点。t 为已过秒数，h 为第一可见常驻敌人的分桶血量。t 小于 10、没有血量或 h 等于 100 时采用统一的 150 秒先验。其他时刻按 `5 * floor(floor(t/5)*h/(100-h)+0.5)` 粗估剩余秒数，限制在 5 至 360。x[1] 写入估算，x[2] 清零，敏锐的 x[3:12] 由同一估算重算。固定时间下的模拟血量与进度相关，分桶只能降低精度，不能消除相关性。只读取已经发射的数量，不读取预排的飞行命中时刻。已存在的冷却、引导和持续效果保持当前读数。
 
## 第三轮动作与目标

第三轮独立生成 `build/third-bridge`，继承封存的 RLYACT01 和 RLYV2R02 权重。第三轮头为 RLYV3R01。旧模型与未开启目标分支的动作继续按原规则指定主目标。旧二进制仍可显式传给 Pool，历史调用使用 `legacy_dtype(width)`，第三轮默认使用 `dtype(width)`。同一份旧模型可以加载到两代引擎。新轨迹在原有 value 字段之后追加下表，字段紧密连续。

| 字段 | NumPy 类型 | 含义 |
| --- | --- | --- |
| m | float32[128] | 归一到 [0, 1] 的补充机制状态，前 80 项每个活跃目标占 10 项 |
| target_mask | uint8[64] | 动作 i 的第 t 位为 1 表示允许指向敌人 t。非法动作、等待和没有敌对目标的动作均为 0 |
| cast | int32 | 本次动作的目标槽，非定向或友方动作记 −1 |
| label_cast | int32 | 与 label 配对的教师目标槽。无标签或无敌对目标时记 −1 |
| current | int32 | 选择之前的主目标槽，无可用主目标为 −1 |
| target_scores | float32[8] | 已选动作指向各合法目标的原始分数。无效位和教师轨迹清零 |
| entity | int32[8] | 单场内按敌人首次出现递增的实体编号，空槽为 −1。仅供核验，不进入模型 |

目标槽从 0 到 7，顺序与 x 和 z 所用的当前存活敌人列表相同。界面名 target_1 对应槽 0。每个实体的出现由 SimC 本轮生成编号确认。退场后的槽位可以再用，同一对象再次生成也会得到新的本地编号。已发生的时间和当前状态用于观测，不读取后续增援表、退场时刻、原生目标排序结果或尚未发生的伤害。当前血量仅对常驻敌人分桶。额外诊断 `Result.mechanism` 按场次返回与 metrics 对齐的 id 和 64 个 float64 计数及读数，定义见 `mechanism.hpp`。

选择前先检查资源、冷却、队列、可用时机、职业覆写和技能目标。可直接指定其他敌人的动作由 `targets.inc` 的专精和技能清单限定，另对候选敌人检查存活、免疫、距离和技能本身的 target_ready。轮回之触和灵魂收割还会检查仅副目标满足条件的情况。未经开放的技能保留原有指向方式。增辉的先知先觉仍通过独立友方动作编码，敏锐专用桥保留原有动作空间。显式 target_N 动作使用原生 retarget 并受原有切换频率与 GCD 限制。定向施法只修改技能实例的目标，提交时复核实体和主目标。施法途中发生的死亡、打断或失效由 SimC 处理。

策略先在合法动作上选择 a，再在该动作的候选位上选择 t。两个分布采用相同温度，采样各有独立随机流。lp 存储两次选择的对数概率之和。等待、单个合法目标和未开启的分支不产生额外对数概率。贪心模式的 lp 为 0，目标同分优先当前主目标，其次取最低合法槽。记录 BC 或在子进程内获得 DAgger 标注时使用示范动作实际指向的敌人。候选掩码在教师查询之前已经固定。

`target_checks` 仅使用封存任务中的两个训练锚点、旧模型和独立诊断种子，逐项对照两代引擎的旧轨迹、原生与教师得分、DAgger 查询前后的轨迹。另用五个只在临时目录生效的测试头检查持续伤害是否落到副目标，重算联合采样对数概率，并检查显式切换、退场和修改未来增援时间后的前缀。针对仅有副目标符合条件的轮回之触，`scenarios` 还会分别检查原生示范和受控策略。完整结果在 `out/v3/bridge/targets.json` 和 `scenarios.json`，通过 `verify` 后生成 `out/v3/bridge/checks.md` 中文摘要。这些记录只用于功能验证。

## 轨迹与指标

`summary` 返回每场 score、metrics，以及整批 cpu 与 time 秒数。`off` 只有指定接管切点时才生成代理指标，且无模型推理。`learn` 保留每个可选择步骤，`full_learn` 另保留合法掩码只有一位的强制步骤。固定公共步骤、路由、无法映射的原生副目标动作另由旧桥统计，不作为策略标签。对高频轮询专精宜使用小批次。

`dagger` 按战斗时间分层最多查询 6 至 12 次，记录所有非强制决策。只在子进程恢复原始输出条件和目标条件，沿原生列表查询，包括零时长 run_action_list 路由，不执行输出技能或推进时钟。分支返回原生动作和目标组成的一对标签。没有查询、碰到不可控公共步骤或无法投影到合法掩码时 label 与 label_cast 同为 −1。原生动作变量基于模型已访问的状态，不会复原另一条示范轨迹的变量历史。

轨迹由栈上的缓冲区整行拼装，直接写入独立文件。DAgger 在派生子进程前用栈缓冲区读取 Linux 线程目录，拒绝多线程进程。这两处避开了会改变 SimC 堆地址复用的分配。旧版在吞噬恶魔猎手 `train_017` 的诊断种子 30870009489 曾出现 learn 和 summary 不一致。修复保留原生 SimC 逻辑，回归以旧版正常 summary 为准。记录模式的历史差异和独立开关实验留在 `out/v3/bridge/before-observer-fix/`。

`observer` 使用第三轮已经生成的训练面板，复核吞噬恶魔猎手全部 80 个配置的旧头摘要。另对上述失败案例逐一比较原生路径、教师、普通轨迹、含强制步的轨迹以及 6、8、12 次查询预算下的非标签字段。结果单独写入 `observer.json` 并包含在 `verification.json`。复核只访问训练配置，使用同一批冒烟种子。若面板在其他位置，向 `--panel` 传入对应目录。

`steps` 的 NumPy dtype 见 engine.py。`x` 沿用专精 schema，`prior` 为旧 MLP 原始分数，`target` 为控制策略最终分数且非法位清零，均向右补零到 64；teacher 未载入策略时两者均为零。value 是当前头的价值输出。hist 的 12 行从近到远，分别为动作 ID、距前一步秒数、前两种资源比例、嗜血剩余、GCD 剩余、目标数、有效位。只存已选的非强制步，首步间隔为零，强制步骤不推进历史，预热与每场独立清零。

| z 下标（右端不含） | 内容 |
| --- | --- |
| 0–8 | 时钟、前两项资源比例、嗜血剩余、GCD 剩余、目标数、引导与施法剩余 |
| 8–16 | 引导下次跳秒数、当前总时长、已跳次数、排队标记、活跃宠物数、宠物施法数、宠物引导数、最近宠物施法结束剩余 |
| 16–34 | 最多三项资源各六列，距上个非强制步骤的获得、花费、溢出按上限归一，当前每秒回复比例、线性回满秒数、已满；无自然回复时回满秒数为零 |
| 34–44 | 力敏智、当前攻强与法强、暴击急速精通全能评级、自身活跃效果数。攻强法强取基础缓存值除以 1e5，敏锐为零。三项属性和四项评级取相对 initial.stats 的差值除以 max(1, 初始绝对值) |
| 44–64 | 前 20 个配置增益的当前值 |
| 64–192 | 32 个动作槽各四列，绑定技能当前 execute_time、gcd、完整充能剩余、已发射且仍在飞行的事件数 |
| 192–256 | 8 个目标槽各 8 个配置 DoT 的下次跳剩余，按 schema.dots 顺序；野德末两列另加 lunar_inspiration 和 moonfire |

时间统一用秒。缺失、不适用或无事件时为零。技能读数基于绑定的前台实例，实际施法时仍可能因目标、资源、临时效果而变化。飞行信息限于当前在途数量，不调用随机飞行时间函数，不取命中或伤害结果。敏锐的旧专用模块缺少通用属性缓存保护，直接技能按瞬发和触发 GCD 处理，未额外采集配置增益值、DoT 与飞行事件。宠物为汇总状态，不枚举宠物每条技能。资源计数是 SimC 实际记账量，未经过资源接口的职业专属弃置不能由此推算。

`metrics` 的 opening、gained、spent、overflow 依 schema.resources 顺序补到三维，敏锐按能量、连击点。opening 取首个非强制观测；累计量来自 SimC iteration_resource 系列。waits 含强制等待，actions 是所有非零选择，包含换目标，forced 为强制步数。inference_ns 统计非强制旧先验、条件头和合法采样的累计墙钟纳秒，不含状态构造、扰动、进程派生或文件写入。除以 inference_count 得每次耗时。wave_time 是首次非强制观测到活跃增援的秒数，无则 -1；同步保留当前资源、活跃自身增益数、冷却未就绪的绑定技能数、全部目标已累计承伤。承伤仅进入统计，不进入观测。


接管指标中的 prefix_damage 是所有目标在首次切点选择前累计承受的实际伤害，包含宠物和增辉队友；prefix_calls 是此前的原生选择入口次数。两者仅用于核验，不是模型输入。接管场景给出的 score 为整场 DPS，含接管前的原生前缀。

审计使用训练面板的两套基础天赋。三项无历史模型的实验专精，使用固定优先度的合成 RLYACT01 测试代理执行协议与合法性检查，文件位于构建目录，仅供测试，不作为训练起点或效果对照。运行 `warmup` 可复核整批和逐场预热的差异及成本。


增辉全队结算、四组 prefix_damage 和 wave_damage 都逐一累加 SimC actor_list 里每名敌人的 iteration_dmg_taken，包含已经离场的增援。固定 target_list 会漏掉增援。最终分数来自 SimC 原生 paired.tsv。独立的 scoring 审计对四个引擎分别运行固定目标与两波增援，核对 summary.tsv 和 paired.tsv 的每场原始伤害、时长、种子及 DPS，另核对第二波退场后第 80 秒接管的前缀与原生对照。审计报告位于 out/v3/bridge/scoring.json。
