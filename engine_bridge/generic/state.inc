  // 只读当前资源、公开属性和现存的效果。find 不会为未访问的敌人创建战斗数据。
  void observe( execute_type et, mask_t mask )
  {
    unsigned pos = 0;
    const auto add = [&]( double v ) {
      if ( pos >= spec.width || !std::isfinite( static_cast<float>( v ) ) )
        throw std::runtime_error( "通用状态维数异常或出现非有限量" );
      x[ pos++ ] = static_cast<float>( v );
    };
    const auto pct = []( double value, double maximum ) {
      return maximum > 0 ? 100.0 * value / maximum : 0.0;
    };
    const auto seconds = []( timespan_t t ) { return std::clamp( t.total_seconds(), 0.0, 600.0 ); };
    const auto haste = []( double ratio ) { return ratio > 0 ? 1.0 / ratio - 1.0 : 0.0; };
    const auto elapsed = p.sim->current_time().total_seconds();
    const auto& targets = p.sim->target_non_sleeping_list;
    const auto prev = p.prev_gcd_actions.empty() ? -1 : id_for( p.prev_gcd_actions.back() );
    const auto prev_off = p.off_gcdactions.empty() ? -1 : id_for( p.off_gcdactions.back() );
    add( elapsed );
    add( std::max( 0.0, p.sim->max_time.total_seconds() - elapsed ) );
    add( p.sim->fixed_time && p.sim->vary_combat_length == 0 );
    add( et == execute_type::OFF_GCD );
    add( et == execute_type::CAST_WHILE_CASTING );
    add( p.gcd_ready > p.sim->current_time() ? ( p.gcd_ready - p.sim->current_time() ).total_seconds() : 0 );
    add( p.in_combat );
    add( p.is_moving() );
    add( static_cast<double>( targets.size() ) );
    for ( unsigned n = 1; n <= 5; ++n )
      add( targets.size() == n );
    add( targets.size() >= 6 );
    add( pct( p.resources.current[ RESOURCE_HEALTH ], p.resources.max[ RESOURCE_HEALTH ] ) );
    add( spec.caster );
    add( static_cast<int>( p.primary_resource() ) );
    add( p.cache.agility() );
    add( p.cache.intellect() );
    add( p.cache.strength() );
    add( p.cache.attack_power() );
    add( p.cache.attack_crit_chance() );
    add( p.cache.spell_crit_chance() );
    add( haste( p.cache.attack_haste() ) );
    add( haste( p.cache.spell_haste() ) );
    add( p.cache.mastery_value() );
    add( p.cache.damage_versatility() );
    add( p.potion_used );
    add( p.channeling != nullptr );
    add( p.executing != nullptr );
    add( prev );
    add( prev_off );

    for ( auto resource : spec.resources )
    {
      const auto now = p.resources.current[ resource ];
      const auto maximum = p.resources.max[ resource ];
      add( now );
      add( maximum );
      add( maximum - now );
      add( pct( now, maximum ) );
      add( p.resource_regen_per_second( resource ) );
    }
    for ( unsigned i = 1; i < spec.direct_end(); ++i )
    {
      auto* action = foreground[ i ];
      add( ( mask & bit( i ) ) != 0 );
      if ( action )
      {
        probe_t scoped( *action );
        add( static_cast<int>( action->type ) );
        add( static_cast<int>( action->current_resource() ) );
        add( action->cost() );
        add( action->base_execute_time.value().total_seconds() );
        add( action->trigger_gcd.total_seconds() );
        const auto* cd = action->cooldown;
        add( cd->up() );
        add( cd->remains().total_seconds() );
        add( cd->charges_fractional() );
        add( ( cd->charges > 1 ? cd->current_charge_remains() : cd->remains() ).total_seconds() );
        add( cooldown_t::cooldown_duration( cd ).total_seconds() );
      }
      else
        for ( unsigned j = 0; j < 10; ++j )
          add( 0 );
      add( prev == static_cast<int>( i ) );
      add( prev_off == static_cast<int>( i ) );
    }
    for ( unsigned i = 0; i < spec.buffs.size(); ++i )
    {
      auto*& buff = player_buffs[ i ];
      if ( !buff )
        buff = buff_t::find( &p, spec.buffs[ i ] );
      const int stacks = buff ? buff->check() : 0;
      add( stacks > 0 );
      add( stacks );
      add( stacks ? seconds( buff->remains() ) : 0 );
    }
    for ( unsigned i = 0; i < spec.slots; ++i )
    {
      auto* enemy = i < targets.size() ? targets[ i ] : nullptr;
      add( enemy != nullptr );
      add( enemy && enemy == p.target );
      add( attackable( enemy ) );
      add( ( mask & bit( spec.direct_end() + i ) ) != 0 );
      for ( const auto name : spec.debuffs )
      {
        const auto* debuff = enemy ? buff_t::find( enemy, name, &p ) : nullptr;
        const int stacks = debuff ? debuff->check() : 0;
        add( stacks );
        add( stacks ? seconds( debuff->remains() ) : 0 );
      }
      for ( const auto name : spec.dots )
      {
        const auto* dot = enemy ? enemy->find_dot( name, &p ) : nullptr;
        add( dot ? dot->current_stack() : 0 );
        add( dot && dot->is_ticking() ? seconds( dot->remains() ) : 0 );
      }
    }
    // v3 的附加字段。只查询当前已开始的施法与飞行事件，不读取命中结果。
    const auto* cast = p.executing;
    const auto* channel = p.channeling;
    const auto* dot = channel ? channel->find_dot( channel->target ) : nullptr;
    add( id_for( cast ) );
    add( cast && cast->execute_event ? seconds( cast->execute_event->remains() ) : 0 );
    add( cast ? target_slot( cast->target ) : 0 );
    add( id_for( channel ) );
    add( dot && dot->is_ticking() ? seconds( dot->remains() ) : 0 );
    add( channel ? target_slot( channel->target ) : 0 );
    for ( unsigned i = 1; i < spec.direct_end(); ++i )
    {
      std::size_t count = 0;
      bool primary = false;
      for ( const auto* action : projectiles[ i ] )
      {
        count += action->num_travel_events();
        primary = primary || ( p.target && action->has_travel_events_for( p.target ) );
      }
      add( static_cast<double>( count ) );
      add( primary );
    }
    for ( unsigned i = 0; i < spec.slots; ++i )
    {
      const auto* enemy = i < targets.size() ? targets[ i ] : nullptr;
      // 随机时长和临时增援的内部生命曲线可能反映尚未发生的退场事件。
      const bool known = enemy && p.sim->fixed_time && p.sim->vary_combat_length == 0 && !enemy->is_add();
      add( known );
      add( known ? std::clamp( enemy->health_percentage(), 0.0, 100.0 ) : 0.0 );
    }
    if ( pos != spec.width )
      throw std::runtime_error( "状态字段数量与专精清单不符" );
  }
