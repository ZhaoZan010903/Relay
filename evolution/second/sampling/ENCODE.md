# 从单人 .simc 生成静态输入

在项目根目录运行。依赖本地固定版本 SimC、`out/v2/sampling/inspect`、`out/v2/sampling/pack` 和含 SciPy 的采样环境。探针缺失时按 [采样说明](README.md) 仅执行 build_probe。命令不会重新生成面板。

```bash
nice -n 15 taskset -c 0 build/metrics-venv/bin/python -m evolution.second.sampling.encode_profile \
  out/v2/sampling/pack/train/mage_fire/train_016.simc --out out/v2/sampling/example-fire

nice -n 15 taskset -c 0 build/metrics-venv/bin/python -m evolution.second.sampling.encode_profile \
  out/v2/sampling/pack/train/evoker_augmentation/train_033.simc --fixed-team --out out/v2/sampling/example-team

nice -n 15 taskset -c 0 build/metrics-venv/bin/python -m unittest evolution.second.sampling.test_encode_profile
```

命令打印结果目录 `<out>/<专精>`。该目录的 `actor.simc` 和 `static.f32` 应配对传给桥的 Task.profile 与 Task.static。后者没有文件头，是按冻结 schema 顺序写入的 656 个小端 float32，共 2624 字节，无需二次归一化。模型权重和运行时状态由推理调用者提供。`metadata.json` 含 group、专精、触发效果、物品和专精节点明细、真实回读属性及警告。`source_sha256` 对应原始输入，`profile_sha256` 对应规范化后用于模拟的角色。文件还记录 schema、探针、静态输入、装备和天赋摘要。离线调用务必检查模型与 schema 一致。

## 支持范围

- 项目内的 UTF-8 `.simc` 文件，最大 512 KiB。每行写一个完整字段，允许空行和整行注释。输出必须是项目内全新目录，禁止写入冻结面板。禁止外部路径、裸文件名导入、变量、网络导入、模拟参数、额外角色和自定义动作列表。已有完整对应专精训练 APL 可以保留，省略时自动补入同一份 APL。角色以 `mage="示例"` 等职业声明开头，需写明 `level=90`、`race`、`spec`、第二版 `talents` 串。支持 pack/roster.json 中 27 个标为 supported 的输出专精。仅支持相应的 attack 或 spell 职责，省略时从训练基线补入。
- 装备使用采样面板的标准栏位名和逗号分隔的物品参数，含显式 `id`。可省略物品名，如 `head=,id=249997,...`。保留主副属性预算覆盖和装等缩放，勿把合成预算当作可获得配装。与面板相同，要求装备齐全（副手可省略）、两枚不同戒指、两个不同且有已识别效果的饰品。检查物品 ID、栏位、等级、职业掩码、英雄选择和生效等级，按单人或固定团队执行本地 SimC 1 秒初始化回读，不读取得分。平均装等不设下限，远离训练分布时精度未知。仅接受代码中 FIELDS 和 ITEM_OPTIONS 列出的选项。检查只保证本地 DBC、固定面板契约和该版 SimC 支持，不证明游戏内的掉落、强化、所有天赋路径前置条件或所有组合均可实际获取。
- 禁用嗜血，外部场景可通过桥单独调度。增辉必须加 `--fixed-team`，输入仍只有主角，输出文件夹另外包含四个已核对摘要的盟友。使用 team 引擎和团队 DPS。单人增辉、自定义队伍、治疗和坦克不支持。
- 单元测试使用训练夹具覆盖火法、敏锐、增辉及拒绝用例。独立抽查 27 个专精各一份训练输入的静态文件与清单中 float32 的逐字节对照见 `out/v2/sampling/encode.train.audit.json`。
