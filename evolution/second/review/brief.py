"""Readable Chinese results with the same numeric source as the workbook and browser view."""

from __future__ import annotations

from datetime import UTC, datetime
from .data import GROUPS, PROMOTION, REASONS
from .workbook import ranking
from .changes import addition


def pct(x, n=2):
    return "—" if x is None else f"{x:+.{n}%}"


def pp(x):
    return "—" if x is None else f"{100 * x:+.3f}"


def ci(r):
    return " 至 ".join(pct(v) for v in r["ci95"])


def effect(r):
    return pct((r or {}).get("gain"))


def text(d):
    dry = d["proof"]["dry"]
    cohort = d["class_averages"]
    a = cohort.get("actor")
    team = cohort.get("team")
    total = cohort["all"]
    pooled = total["outcomes"]
    t = total["training"]
    results = ranking(d)
    head = []

    def put(s=""):
        head.append(s)

    def table(*values):
        put("| " + " | ".join(str(v) for v in values) + " |")

    def header(*columns):
        put()
        table(*columns)
        table(*(["---"] + ["---:"] * (len(columns) - 1)))

    stamp = datetime.fromtimestamp(d["reported"], UTC).strftime("%Y-%m-%d %H:%M UTC")
    release = d["host"].get("status") == "released"
    put("# Relay 第三代 APL · " + ("仅训练集演练" if dry else "全输出专精实测"))
    put()
    put(
        f"开始于 {stamp}　·　仿真版本 {d['game']}　·　计时 {d['elapsed'] / 60:.2f} 分钟"
    )
    put()
    if dry:
        put("**演练结果只核对流水线。整个文档不用于模型验收。**")
    else:
        if not pooled["formal"]:
            put(
                "**本轮没有场景达到正式验收所需的样本量和检验功效。所有涨跌只作探索性描述。**"
            )
        else:
            put(
                f"**主盲测共 {pooled['cells']} 个场景，{pooled['formal']} 个具备正式检验条件，{pooled['passed']} 个通过。**"
            )
        if release:
            put("\n已收回权重和原始证据，已确认释放本轮 Colab 实例。")
        if not d["closed"]:
            put("\n**盲测面板未完成。表格只列已测场景，未完成的配置不得计为通过。**")
    if a:
        q = a["outcomes"]
        put()
        put(
            f"- {a['count']} 个按个人 DPS 计分的专精相对原版平均 **{pct(a['mean'])}**，"
            f"固定面板 95% 描述区间为 {ci(q)}。{a['positives']} 个专精平均高于原版。"
        )
        if a["previous"] is not None:
            put(
                f"- 上轮模型在本轮同场测得 {pct(a['previous'])}。本轮提交与它相差"
                f" **{pp(a['mean'] - a['previous'])} 个百分点**。{a['beat_parent']} 个专精高于上轮，"
                f"{a['retained']} 个沿用原权重。"
            )
            if a["proposal"] is not None:
                put(
                    f"- 每个专精在开发集选出的新候选平均 {pct(a['proposal'])}。"
                    "新候选用于观察本轮更新效果，未通过开发集回归检查时仍以封存的原权重计分。"
                )
        put(
            f"- 初代基准平均 {pct(a['v1'])}，提交模型比初代改变 {pp(a['mean'] - a['v1'])} 个百分点。"
            f"{a['beat_v1']} 个专精平均高于初代。开发集另有 {a['initial_guard']} 个专精"
            "部署时优先考虑初代，此建议不改变测试权重。"
        )
        put(
            f"- 个人计分的 {q['cells']} 个场景中 {q['negative']} 个低于原版，退化比例 {q['drop_rate']:.1%}。"
            f"第 10 百分位 {pct(q['p10'])}，最差 {pct(q['worst'])}。"
        )
        if a["groups"].get("joint_in") and not dry:
            put(
                f"- 排除低装等外推后，个人计分专精的平均变化为 {effect(a['groups']['joint_in'])}。"
            )
        if team:
            z = team["outcomes"]
            put(
                f"- 增辉固定五人队的总 DPS 平均 {pct(team['mean'])}，第 10 百分位 {pct(z['p10'])}，"
                f"最差 {pct(z['worst'])}。该指标单列，不混入个人成绩。"
            )
    addition(d, results, put, header, table, pct, pp)
    put()
    put("## 各专精实测")
    put()
    put(
        "每个配置先用配对种子计算两组平均 DPS 的比值减一，各场景等权汇总。先验与提交模型都以原版为分母，差值单位为百分点。"
        "训练场次包含采集、对照、筛选和回归，PPO 是其中的探索子集。配对数只含主面板。"
    )
    header(
        "专精",
        "训练场次",
        "PPO",
        "搜索代",
        "采纳",
        "主测配对",
        "先验",
        "提交模型",
        "差值",
        "P10",
        "最差",
        "退化比例",
        "正式通过",
    )
    for r in results:
        u = r["all"]
        table(
            r["name"] + ("（团队）" if r["team"] else ""),
            f"{r['training']['games']:,}",
            r["training"]["ppo"],
            r["generations"],
            r["promotions"],
            f"{u['pairs']:,}",
            pct(r["v1"]),
            pct(u["gain"]),
            pp(r["change"]),
            pct(u["p10"]),
            pct(u["worst"]),
            f"{u['drop_rate']:.1%}",
            f"{u['passed']} / {u['formal']}" if u["formal"] else "样本不足",
        )
    put()
    put(
        "继承先验的专精使用原有 MLP。平衡、湮灭和增辉最初缺少历史权重，以固定配置模仿模型为先验。"
        "开发集比较多个候选后，每个专精只封存一份策略。复核包保留封存候选的出处和校验值。"
    )
    put()
    put("## 配置泛化与非标准起手")
    put()
    put(
        "训练配置数、天赋数和装备数均为专精内实际使用的数量。有效节点等级决定天赋签名。物品、属性、套装和特殊效果共同决定装备签名。"
        "接管列统计包含原生前缀的全程，和其他分组有交叉。仅接管后收益见工作簿。"
    )
    header(
        "专精",
        "配置",
        "天赋",
        "装备",
        "未见天赋",
        "未见装备",
        "两者均新",
        "低装等",
        "中途接管",
        "动态增援",
        "最差配置",
    )
    for r in results:
        u = r["configs"]
        table(
            r["name"],
            u["train_configs"],
            u["talents"],
            u["equipment"],
            *(
                effect(r["groups"].get(k))
                for k in ("talent", "gear", "joint", "low", "takeover", "waves")
            ),
            r["worst"],
        )
    if a:
        put()
        put("### 个人 DPS 的分组结果")
        header(
            "条件", "场景", "配对", "平均", "95% 描述区间", "P10", "最差", "退化比例"
        )
        for k, label in {
            **GROUPS,
            "normal": "正常起手",
            "takeover": "中途接管",
            "waves": "动态增援",
        }.items():
            f = a["groups"].get(k)
            if f:
                table(
                    label,
                    f["cells"],
                    f"{f['pairs']:,}",
                    pct(f["gain"]),
                    ci(f),
                    pct(f["p10"]),
                    pct(f["worst"]),
                    f"{f['drop_rate']:.1%}",
                )
        if a["suffix"] is not None:
            put(
                f"\n扣除接管前原版已完成的伤害，后半段的配对平均变化为 {pct(a['suffix'])}。"
            )
        put()
        put("### 属性与物品变化")
        put()
        put(
            "以下场景按输入分组，可能彼此重叠。区间端点来自该专精的训练配置，属性用 SimC 回读的初始评级。分组结果受职业、天赋和战斗环境共同影响，不能解释为属性的因果效应。"
        )
        header("场景", "涉及专精", "场景数", "平均", "P10", "最差", "低装等场景")
        for name, b in a["by_domain"].items():
            if " · " in name and not name.startswith("急速"):
                continue
            table(
                name,
                b["specs"],
                b["cells"],
                pct(b["gain"]),
                pct(b["p10"]),
                pct(b["worst"]),
                b["kinds"].get("low", 0),
            )
    put()
    put("## 最差场景与验收")
    put()
    put(
        "下表逐专精列出最差场景的原始平均值。完整的场景、批次、配置摘要和失败原因见 Excel 或交互报告。"
    )
    header(
        "专精",
        "配置",
        "起手与目标",
        "原版 DPS",
        "先验 DPS",
        "提交模型 DPS",
        "提交模型变化",
        "独立复测",
        "未通过原因",
    )
    for r in results:
        c = next(u for u in r["cases"] if u["cid"] == r["worst"])
        why = "、".join(REASONS[k] for k in c["reasons"]) or (
            "通过" if c["passed"] else "未达验收"
        )
        table(
            r["name"],
            c["cid"],
            c["description"].replace("|", "/"),
            *(f"{c['dps'][k]:,.0f}" for k in ("native", "v1", "v2")),
            pct(c["gain"]),
            pct(r["worst_replay"].get("extra", {}).get("gain")),
            why,
        )
    poor = min(
        (r for r in results if not r["team"]),
        key=lambda r: r["all"]["worst"],
        default=None,
    )
    if poor:
        put()
        put(
            f"个人 DPS 主测降幅最大的是{poor['name']}的 `{poor['worst']}`。"
            "固定这个配置，在各自的种子组内按每对相对收益排序，比较最低和最高的四分之一。"
        )
        for phase, v in poor["worst_replay"].items():
            low, high = v["lower"], v["upper"]
            name = "主测" if phase == "test" else "独立复测"
            extra = ""
            resources = poor["configs"]["resources"]
            if resources and all(q["waste"][0] is not None for q in (low, high)):
                extra = f"资源一（{resources[0]}）溢出比例分别为 {low['waste'][0]:.1%} 和 {high['waste'][0]:.1%}。"
            put(
                f"- {name} {v['pairs']} 对中有 {v['wins']} 对高于原版。低组、高组每场平均非等待动作分别为 "
                f"{low['nonwait']:.1f} 和 {high['nonwait']:.1f} 次，等待分别为 {low['waits']:.1f} 和 {high['waits']:.1f} 次。"
                + extra
            )
        put()
        put(
            "非等待动作可能包括切换目标，等待次数包含强制等待，不能直接换算为损失秒数。"
            "分组在评估结束后完成，仅显示伴随现象。汇总记录不足以确定哪一次选招导致掉伤害。"
        )
    put()
    put(
        f"基准固定同版本、同人物、同目标和增援、同战斗时长、同药水和嗜血、同延迟、同种子。"
        f"预注册家族大小 {d['gate']}，单侧配对 t 检验，Bonferroni 控制整体一类错误 5%。"
        "每个场景须三批独立种子，每批至少 200 对并达到预设 90% 检验功效，三批收益均为正，整体提升至少 0.5%，且校正后的提升下界为正。"
    )
    put()
    put(
        "95% 描述区间按固定面板估算配对种子的随机误差，不涵盖所有可能人物配置。"
        "每个专精准入要求所有已注册场景通过。功效不足和实际收益为负分别记录。"
    )
    status = total["failure_counts"]
    put(
        "\n各项同时统计，同一个场景可有多项未通过。"
        + "，".join(f"{REASONS[k]} {n} 个" for k, n in status.items())
        + "。"
    )
    if a and a["replication"]:
        z = a["replication"]
        put(
            f"\n单独的种子复测覆盖 {z['n']} 个个人计分场景，主测对应子集平均 {pct(z['primary']['gain'])}，复测 {pct(z['confirm']['gain'])}。"
            f"{z['signs']} 个场景方向一致。复测未参与权重选择或正式验收，也未与主测合并。"
        )
    if a:
        put()
        put("## 同一策略屏蔽部分输入后的变化")
        put()
        put(
            "只屏蔽提交模型新增分支，先验中的原有同类信息仍可用。差值按完整模型减对照的 DPS 除以原版 DPS 计算，正数表示完整模型占优。"
            "这项诊断使用同一组冻结权重，没有重新训练各变体。"
        )
        header(
            "对照",
            "个人场景数",
            "配对数",
            "分数发生变化",
            "差值（百分点）",
            "95% 描述区间（百分点）",
        )
        for name, label in (
            ("v1", "先验"),
            ("previous", "上轮权重"),
            ("no_targets", "关闭策略直接选择技能目标"),
            ("no_history", "去掉 12 步历史"),
            ("no_config", "去掉静态配置"),
            ("no_mechanics", "去掉动态机制"),
        ):
            u = a["paired"].get(name)
            if u:
                table(
                    label,
                    u["cells"],
                    u["pairs"],
                    u["changed"],
                    pp(u["mean"]),
                    " 至 ".join(pp(n) for n in u["ci95"]),
                )
    put()
    put("## 训练和资源")
    put()
    put(
        f"- 共 {d['proof']['episodes']:,} 场计分模拟。训练 {t['games']:,} 场，开发 {total['games']['dev']:,} 场，"
        f"主测 {total['games']['test']:,} 场，复测 {total['games']['extra']:,} 场。另有 {d['stats']['warmups']:,} 场预热。"
    )
    put(
        f"- 教师监督步骤 {t['teacher']:,}，DAgger 有效标签 {t['dagger']:,}，PPO 探索 {t['ppo']:,} 场，"
        f"策略步骤 {t['steps']:,}。搜索 {d['generations']} 代，训练内采纳 {t['promotion']} 次。"
    )
    reasons = d["proof"]["search"]["reasons"]
    put(
        "- "
        + "，".join(
            f"{PROMOTION[k]} {n} 次"
            for k, n in sorted(reasons.items(), key=lambda r: -r[1])
        )
        + "。"
    )
    h = d["hardware"][-1]
    cpu = d["cpu"]
    put(
        f"- {h['accelerator']}，{h['workers']} 个 CPU 工作进程。SimC 累计 {cpu['sim_cpu'] / 3600:.2f} 核时，"
        f"平均占用 {cpu['sim_cores']:.2f} 个核。拟合函数累计 {d['fit_seconds']:.1f} 秒，与模拟可并行。"
    )
    if cpu["tree_share"] is not None:
        put(
            f"- 控制进程及后代独立抽样覆盖 {cpu['measured_seconds'] / 60:.1f} 分钟，约占可用 CPU 的 {cpu['tree_share']:.1%}。"
        )
    host = d.get("host", {})
    if host.get("status") == "released":
        note = (
            f"- 训练程序记录 {d['proof']['checkpoints']} 次检查点提交，Linux 收到 {host['snapshot_count']} 份增量快照。"
            f"重建云端实例 {host['restored']} 次。"
        )
        if host.get("local_reconnections"):
            note += f"Linux 接收进程重新连接 {host['local_reconnections']} 次，重新连接本身不触发重训。"
        put(note)
    readings = d["resource"]["all"]
    if "gpu_pct" in readings:
        samples = readings["gpu_pct"]
        put(
            f"- GPU 共 {samples['n']} 次采样，平均 {samples['mean']:.2f}%，观测到的峰值 {samples['max']:.1f}%。"
            f"显存峰值 {readings.get('vram_mib', {}).get('max', 0):,.0f} MiB。短时运算可能落在采样间隙。"
        )
    p = d["project"]
    u = p["both"]
    if u["cells"]:
        put(
            f"- 按开发集设计功效，若用两组策略对已测配置重新独立验收，名义上需要 {u['required_pairs']:,} 对。"
            f"按当前每类场景原版加提交模型的 CPU 时间外推，约 {u['cpu_h']:.1f} 核时，相同有效并发约 {u['wall_h']:.1f} 小时。"
            "估计包含本轮预热开销，不含重训或资源排队。大批量时每对成本会变化。"
        )
    if p["normal"]["cells"] and p["takeover"]["cells"]:
        put(
            f"- 每对主测的原版加提交模型 CPU 耗时，正常起手 {p['normal']['pair_ms']:.1f} ms，中途接管 {p['takeover']['pair_ms']:.1f} ms。"
            "中途接管逐种子保留原生预热和前缀。"
        )
    latency = total["latency"]["v2"]
    if latency["n"]:
        put(
            f"- 云端仿真内提交模型平均推理 {latency['us']:.1f} µs，累计 {latency['n']:,} 次有选择的决策。"
            "测量含先验、条件修正和合法动作选择，不含采集状态和进程启动。"
        )
    if d.get("inference"):
        s = d["inference"]["summary"]
        put(
            f"- 导出后回放 {s['rows']:,} 个训练观测，C++20 非法选招 {s['illegal']} 次，与 PyTorch 默认 CPU 路径选招不同 {s['python_disagreements']} 次。"
            f"各专精独立版延迟中位数的中位数 {s['portable_us']['p50']:.1f} µs，P95 的中位数 {s['portable_us']['p95']:.1f} µs。"
        )
        if s.get("legal_scores"):
            put(
                f"- 默认矩阵求和下，{s['legal_scores']:,} 个合法分数有 {s['blas_score_outliers']} 个超出绝对 0.0001 加相对 0.000025 的诊断容差。"
                "改用与 C++ 相同的逐输入 FP32 累加顺序后，PyTorch 的分数、价值与选招均逐项相同。"
            )
    if d.get("postflight"):
        o = d["postflight"]
        put(
            f"- 本地主机对训练配置回放了 {o['trials']} 种开场，其中 {o['exact']} 个原版结果逐值复现，"
            f"另做 {o['pairs']} 组双波增援接管检查，三个策略的前缀一致。功能验证不计入正式成绩。"
        )
        if "rogue_subtlety" in o["openings"]:
            steps = o["openings"]["rogue_subtlety"][0]
            put(
                f"- 敏锐潜行者固定单目标起手，该样本原版首个非等待动作为 `{steps['teacher']['first']}`，提交模型为 `{steps['v2']['first']}`。"
            )
    if d.get("roundtrip"):
        o = d["roundtrip"]
        put(
            f"- {o['n']:,} 个训练人物重新导入后，对照同一编码契约的 {o['n'] * o['dimension']:,} 个 float32 值逐字节一致。"
        )
    if d.get("kit", {}).get("local_fights"):
        o = d["kit"]["local_fights"]
        put(
            f"- {len(o['specs'])} 个训练人物用封存模型各做一场中途接管回放，记录 {o['decisions']:,} 次自由决策。"
            f"从第 50 秒起各取最多 16 帧，共 {o['frames']} 帧，独立 C++ 程序与仿真内选招不同 {o['mismatches']} 次。"
            "复核包 checks/trajectories 目录提供这些输入及每场选招清单。"
        )
    if "exposure" in d["proof"]:
        v = d["proof"]["exposure"]["total"]
        put()
        put("## 动作与状态覆盖")
        put()
        put(
            f"本轮保存的监督库有 {v['teacher']:,} 行原版示范和 {v['dagger']:,} 行 DAgger 标签，"
            f"其中 {v['changed']:,} 次查询时教师与策略的选招不同。按专精分别计数，"
            f"{v['legal']} 个动作槽曾经可选，{v['labeled']} 个得到过示范或纠正，"
            f"{v['missing']} 个有合法机会却没有得到正标签。"
        )
        put()
        put(
            "工作簿的“监督覆盖”和“动作覆盖”列出各专精的读数与动作。统计只覆盖本轮保留的监督步骤，包含等待、切换目标和公共槽。"
            "无监督不代表 PPO 没有尝试，教师与策略意见不同也不直接表示伤害损失。"
        )
    if d.get("target_audit"):
        audit = d["target_audit"]
        p = audit["totals"]
        offered = sum(v["offered"] for v in audit["specs"].values())
        positive = sum(v["positive"] for v in audit["specs"].values())
        put()
        put(
            f"其中 {offered} 个切换目标槽曾经可选，记录的显式切换监督共 {positive} 条。"
            f"另在 {p['mapped_specs']} 个提供切换槽的专精上，分英雄天赋回放 {p['fixtures']} 个训练人物，每场五目标、90 秒。"
            f"{p['uses_secondary']} 个专精共出现 {p['secondary']} 次技能指向其他敌人的记录，"
            f"其中 {p['legal_switch']} 次当时有合法的切换选项。原版和开启事件记录后的得分一致。"
        )
        put()
        put(
            "可定向的技能使用合法目标掩码。提交模型可单独选择施法对象，也可选择显式切换主目标。"
            "未启用定向分支的权重沿用原目标规则。技能指向副目标并不意味着需要切换主目标。"
            "下表给出有副目标记录的专精，每项仅含上述训练人物。"
        )
        header("专精", "英雄天赋", "指向副目标", "可切换", "原版技能与次数")
        for k, entry in audit["specs"].items():
            for rec in entry["examples"]:
                if rec["secondary"]:
                    table(
                        d["specs"][k]["name"],
                        rec["hero"],
                        rec["secondary"],
                        rec["legal_switch"],
                        "、".join(
                            f"`{a}` × {b}" for a, b in sorted(rec["actions"].items())
                        ),
                    )
    if d.get("behavior"):
        o = d["behavior"]
        rows = [(k, r) for k, xs in o["records"].items() for r in xs]
        rows.sort(key=lambda x: (-x[1]["v2"]["elapsed"], x[0], x[1]["profile"]))
        put()
        put("## 主动等待的诊断回放")
        put()
        put(
            f"每棵英雄天赋按先验在训练集中的表现选择一个薄弱的正常起手配置，共 {len(rows)} 个，每个回放一个种子。"
            "下表按提交模型最长连续选择等待的首尾间隔展示前五项。原版与提交模型分别取各自连续次数最多的一段。"
            "只统计当时另有合法动作的决策点，中间可能有强制动作或无选择的等待。"
            "间隔不代表空转时长，存在可选技能也不能证明立即使用就能提高输出。"
        )
        header(
            "专精",
            "英雄天赋",
            "训练配置",
            "原版次数",
            "原版间隔",
            "提交模型次数",
            "提交模型间隔",
            "提交模型每次均可选",
        )
        for k, r in rows[:5]:
            u, v = r["teacher"], r["v2"]
            table(
                d["specs"][k]["name"],
                r["hero"],
                r["profile"],
                u["max_run"],
                f"{u['elapsed']:.2f} 秒",
                v["max_run"],
                f"{v['elapsed']:.2f} 秒",
                "、".join(f"`{name}`" for name in v["common"]) or "无共同动作",
            )
    put()
    put("## 适用范围")
    put()
    put(
        f"- 本次使用固定版本 SimC。本轮最低训练平均装等 {d['minimum']}。模拟中包含属性预算干预和 DBC 合成搭配，未逐件证明线上可获得。未见配置仅相对本轮切分。"
    )
    put(
        "- 以自然起手和原生战斗中途接管覆盖不同资源、冷却、充能与增益。不直接写入任意初值，也没有证明任意初值都能处理。"
    )
    put(
        "- 动作受每个专精现有映射和合法掩码限制，部分战前、固定动作和目标选择仍由原版流程处理。时间来自经过分桶的估计。特殊装备效果使用有界摘要。"
    )
    put(
        "- 有限样本和有限动作映射无法证明全局最优。后续训练要使用新的开发和盲测配置，并保留历史测试排除清单。"
    )
    put()
    put(f"SimC `{d['source']}`  ")
    put(f"训练协议 `{d['protocol']}`  ")
    put(f"盲测冻结清单 `{d['lock']}`")
    return "\n".join(head) + "\n"
