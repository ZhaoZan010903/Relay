  // v3 的动作只对应当前已激活的前八名敌人，列表变更后重新计算各槽位。
  // 只返回 SimC 原生 retarget，不直接更改玩家、宠物、技能缓存或伤害目标。
  static constexpr int target_slots = relay_schema::a_default - relay_schema::a_target_1;
  static_assert( target_slots == 8 );
  action_t* retarget = nullptr;
  timespan_t last_retarget = timespan_t::min();
  std::size_t last_retarget_gcd = std::numeric_limits<std::size_t>::max();

  void bind_retarget()
  {
    if ( mode != mode_t::pure && mode != mode_t::teacher )
      return;
    const auto* list = p.find_action_priority_list( "zz_relay_target" );
    if ( !list || list->foreground_action_list.size() != 1 )
      throw std::runtime_error( "切换目标需要一个独立的原生动作" );
    retarget = list->foreground_action_list.front();
    if ( !retarget || retarget->name_str != "retarget" || retarget->signature_str != "retarget" ||
         retarget->background || !retarget->quiet || retarget->trigger_gcd != 0_ms ||
         retarget->use_off_gcd || retarget->use_while_casting || retarget->option.target_number )
      throw std::runtime_error( "切换目标的原生动作配置已被覆盖" );
  }

  bool attackable( player_t* enemy ) const
  {
    return enemy && enemy->is_enemy() && !enemy->is_sleeping() &&
           !( enemy->debuffs.invulnerable && enemy->debuffs.invulnerable->check() ) &&
           direct[ relay_schema::a_eviscerate ]->target_ready( enemy );
  }

  mask_t target_mask( execute_type et ) const
  {
    const auto& targets = p.sim->target_non_sleeping_list;
    // 相同 GCD 内的零冷却技能、排队失败、主动等待均不能刷新切换次数。
    if ( !retarget || et != execute_type::FOREGROUND || targets.size() < 2 ||
         p.queueing || p.executing || p.channeling || p.gcd_ready > p.sim->current_time() ||
         p.gcd_ready <= last_retarget || p.prev_gcd_actions.size() == last_retarget_gcd ||
         !retarget->ready() || !retarget->has_movement_directionality() || retarget->line_cooldown->down() )
      return 0;
    mask_t mask = 0;
    for ( int i = 0; i < target_slots && static_cast<std::size_t>( i ) < targets.size(); ++i )
    {
      auto* enemy = targets[ i ];
      if ( enemy != p.target && attackable( enemy ) && retarget->target_ready( enemy ) )
        mask |= bit( relay_schema::a_target_1 + i );
    }
    return mask;
  }

  action_t* target_action( int chosen )
  {
    auto* enemy = p.sim->target_non_sleeping_list.at( chosen - relay_schema::a_target_1 );
    retarget->set_target( enemy );
    last_retarget = p.sim->current_time();
    last_retarget_gcd = p.prev_gcd_actions.size();
    return retarget;
  }

  void target_state( observation_t& x, mask_t skills ) const
  {
    using namespace relay_schema;
    constexpr int stride = f_target_2_active - f_target_1_active;
    static_assert( stride == 8 && f_legal_target_8 + 1 == relay_schema::features );
    const auto& targets = p.sim->target_non_sleeping_list;
    const auto duration = []( timespan_t value ) {
      return static_cast<float>( std::clamp( value.total_seconds(), 0.0, 600.0 ) );
    };
    for ( int i = 0; i < target_slots && static_cast<std::size_t>( i ) < targets.size(); ++i )
    {
      auto* enemy = targets[ i ];
      const auto offset = i * stride;
      x[ f_target_1_active + offset ] = 1;
      x[ f_target_1_primary + offset ] = enemy == p.target;
      x[ f_target_1_attackable + offset ] = attackable( enemy );
      x[ f_legal_target_1 + offset ] = ( skills & bit( a_target_1 + i ) ) != 0;
      const auto* td = p.find_target_data( enemy );
      if ( !td )
        continue;
      const auto* mark = td->debuffs.deathstalkers_mark;
      const auto* fazed = td->debuffs.fazed;
      const auto* bite = td->dots.goremaws_bite;
      if ( mark && mark->check() )
      {
        x[ f_target_1_mark_stack + offset ] = static_cast<float>( mark->check() );
        x[ f_target_1_mark_remains + offset ] = duration( mark->remains() );
      }
      if ( fazed && fazed->check() )
        x[ f_target_1_fazed_remains + offset ] = duration( fazed->remains() );
      if ( bite && bite->is_ticking() )
        x[ f_target_1_goremaws_bite_remains + offset ] = duration( bite->remains() );
    }
  }
