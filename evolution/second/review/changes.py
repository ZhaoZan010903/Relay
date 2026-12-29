"""Names and display units for confirmed combat events, distinct from policy outputs."""

from ..mechanics.summary import ROGUE, FROST, ENH

# field, display label, unit and the accounting denominator
EVENTS = {
    ROGUE: [
        ("paired_poison_target_share", "双毒同时存在", "rate", "有目标的决策槽"),
        ("garrote_target_share", "绞喉覆盖", "rate", "有目标的决策槽"),
        ("rupture_target_share", "割裂覆盖", "rate", "有目标的决策槽"),
        ("improved_garrote_share", "强化绞喉占比", "rate", "绞喉活跃槽"),
        ("amplifying_overflow_share", "增效毒药满层溢出", "rate", "增效毒药命中"),
        ("amplifying_spent", "增效毒药消耗", "count", "每场"),
    ],
    FROST: [
        ("km_overflow_share", "杀戮机器满层覆盖", "rate", "杀戮机器触发"),
        ("rime_overflow_share", "白霜满层覆盖", "rate", "白霜触发"),
        ("rune_idle_share", "符文恢复通道空闲", "rate", "决策帧"),
        ("rune_grant_overflow_share", "直接回复符文溢出", "rate", "直接回复请求"),
        ("runic_power_overflow", "符能溢出量", "count", "每场"),
        ("km_spent", "杀戮机器消耗", "count", "每场"),
        ("rime_spent", "白霜消耗", "count", "每场"),
    ],
    ENH: [
        ("mw_overflow_share", "漩涡武器溢出", "rate", "实际获得与溢出之和"),
        ("mw_at_cap_share", "漩涡武器满层", "rate", "决策帧"),
        ("mw_spent", "漩涡武器消耗层数", "count", "每场"),
        ("strike_resets", "风暴打击重置", "count", "每场"),
        ("hot_hand_share", "炽热之手生效", "rate", "决策帧"),
        ("tempest_overflow_share", "Tempest 触发溢出", "rate", "Tempest 触发"),
    ],
}
CONDITIONS = {
    "all": "全场景", "single": "固定单目标", "multi": "固定多目标", "waves": "增援",
    "takeover": "中途接管",
}
ARMS = {"previous": "上轮", "proposal": "新候选", "v2": "正式提交"}


def compare(rows, *, full=False):
    for row in rows:
        for context, cohort in row.get("mechanisms", {}).items():
            if not full and context != "all":
                continue
            for key, label, unit, denominator in EVENTS[row["key"]]:
                group = "rates" if unit == "rate" else "per_fight"
                yield (row, CONDITIONS[context], label, unit, denominator, cohort["v2"]["fights"],
                       {name: arm[group][key] for name, arm in cohort.items()})


def formatted(value, unit):
    if value is None:
        return "—"
    return f"{value:.2%}" if unit == "rate" else f"{value:.2f}"


def behavior_probes(data, put, header, table):
    """A within-configuration reference for mechanics that native scoring cannot log."""
    replay = data.get("character_replay")
    if not replay:
        return
    put()
    put("## 原版与提交模型的技能行为")
    put()
    put(f"封存后单独回放 {replay['profiles']:,} 份训练配置，每份 {replay['seconds']} 秒。"
        "同一人物使用相同的独立诊断种子。这里的对照用于解释行为，不计入盲测、选模或训练场次。"
        "副目标施法排除了切换主目标的动作。事件的升降与伤害变化之间仍需单独验证。")
    columns = {
        ROGUE: (("双毒每个时段都有触发", "observations", "both_poisons_each_third", "场"),
                ("副目标施法", "observations", "casts_to_secondary", "次"),
                ("切换主目标", "observations", "explicit_target_actions", "次"),
                ("绞喉覆盖", "rates", "garrote_target_share", "目标帧占比"),
                ("割裂覆盖", "rates", "rupture_target_share", "目标帧占比")),
        FROST: (("杀戮机器满层覆盖", "rates", "km_overflow_share", "触发占比"),
                ("白霜满层覆盖", "rates", "rime_overflow_share", "触发占比"),
                ("符文恢复通道空闲", "rates", "rune_idle_share", "决策占比"),
                ("符能溢出", "per_fight", "runic_power_overflow", "每场")),
        ENH: (("漩涡武器溢出", "rates", "mw_overflow_share", "尝试获得占比"),
              ("漩涡武器消耗", "per_fight", "mw_spent", "层/场"),
              ("风暴打击重置", "per_fight", "strike_resets", "次/场"),
              ("炽热之手期间的熔岩猛击", "observations", "lava_lash_during_hot_hand", "次")),
    }
    header("专精", "配置", "行为", "单位", "原版", "上轮", "新候选", "提交")
    for key, rec in replay["specs"].items():
        for title, section, metric, unit in columns[key]:
            vals = []
            for arm in ("teacher", "inherited", "proposal", "v2"):
                value = rec["arms"][arm][section][metric]
                if section == "observations":
                    vals.append(f"{value:,}")
                else:
                    vals.append(formatted(value, "rate" if section == "rates" else "count"))
            table(data["specs"][key]["name"], rec["rows"], title, unit, *vals)


def addition(d, results, put, header, table, pct, pp):
    if not d.get("third"):
        return
    if d["has_proposal"]:
        put()
        put("## 上轮到本轮的配对变化")
        put()
        put("上轮权重和新候选在同一批新角色、种子与场景上重跑。新候选是开发集评分最高且权重区别于上轮的模型。"
            "正式提交还须通过开发集回归检查，每个专精只有一次提交。盲测中的新候选只作诊断，不能事后替换提交。")
        put()
        put("后三个收益列均以原版为基准。差值按同一场景的两组伤害均值之差除以原版均值，单位为百分点。"
            "CPU 占比只统计训练阶段的 SimC 进程时间，包含对照、筛选和回归。")
        header("专精", "训练 CPU", "训练配置", "提交来源", "上轮", "新候选", "正式提交", "提交减上轮", "新候选减上轮")
        for s in results:
            table(s["name"], f"{s['cpu_share']:.2%}", s["configs"]["train_configs"],
                  "沿用上轮" if s["retained"] else s["winner"], pct(s["previous"]),
                  pct(s["proposal"]), pct(s["all"]["gain"]), pp(s["paired_previous"]["mean"]),
                  pp(s["paired_proposal"]["mean"]))
    if not any("mechanisms" in s for s in results):
        return
    put()
    put("## 三个重点专精的实际事件")
    put()
    put("同一批主盲测按实际战斗数汇总。被动和资源事件含中途接管前缀，决策帧只计模型可以选招的时刻。"
        "覆盖率按决策时可见的目标槽计数，不能等同于持续时间覆盖率。事件频率变化本身无法证明伤害变化的原因。")
    rogue = d["specs"].get(ROGUE)
    if rogue:
        part = rogue["mechanisms"]["all"]["v2"]
        put()
        put(f"刺杀共 {part['fights']:,} 场，战前上毒记录 {part['totals']['apply_poison']:,.0f} 次，"
            f"{part['both_triggered_fights']:,} 场同时观察到致命毒药和增效毒药的实际触发。")
    header("专精", "指标", "分母", "每组场数", "上轮", "新候选", "提交")
    for s, _, label, unit, denominator, n, vals in compare(results):
        table(s["name"], label, denominator, n, *(formatted(vals.get(arm), unit) for arm in ARMS))
    behavior_probes(d, put, header, table)
    put()
    put("### 直接施法与切换目标")
    put()
    put("选择当前技能的合法目标和切换主目标分别计数。下表只统计本轮保留的监督样本。"
        "目标纠正表示 DAgger 记录中技能相同、教师和模型所选敌人不同。")
    header("专精", "教师副目标", "教师切主目标", "DAgger 副目标", "仅目标不同", "提交启用定向的技能数")
    for s in results:
        t = s["supervision"]
        table(s["name"], t.get("teacher_secondary", 0), t.get("teacher_explicit", 0),
              t.get("dagger_secondary", 0), t.get("correct_target_only", 0),
              len(s["heads"]["v2"]["direct_skills"]))
