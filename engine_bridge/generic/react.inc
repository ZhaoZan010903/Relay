    // 与通用 buff.<名称>.react 表达式读取同一当前层数。复用已查到的自身增益，
    // 不创建表达式，不切换 reactable 标志，不读取独立的反应延迟或后续事件。
    for ( auto i : spec.reactive_buffs )
    {
      // sc_druid.cpp 的表达式会把野德的 clearcasting 解析为 clearcasting_cat。
      // 不覆盖 v4.2 中按原名称查找的三列，旧演员沿用相同的输入。
      auto* effect = spec.name == "druid_feral" && spec.buffs[ i ] == "clearcasting"
                       ? feral_clearcasting : player_buffs[ i ];
      add( effect ? effect->stack_react() : 0 );
    }
