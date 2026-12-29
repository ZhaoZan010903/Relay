    if ( devourer )
    {
      const auto& values = *devourer;
      const auto since = [&]( timespan_t at ) {
        return at == timespan_t::min() ? 10000.0 : ( p.sim->current_time() - at ).total_seconds();
      };
      const auto latest = [&]( const auto& actions ) {
        auto at = timespan_t::min();
        for ( const auto* action : actions )
          if ( action->last_used > at )
            at = action->last_used;
        return since( at );
      };
      // 灵魂献祭由角色自己承受。仅查找已存在的持续效果，避免枚举时新建实例。
      const auto* self_dot = p.find_dot( "soul_immolation", &p );
      add( values.souls->eval() );
      add( values.consumed->eval() );
      add( self_dot ? p.get_active_dots( self_dot ) : 0 );
      add( values.base_drain->eval() );
      add( values.maximum->max_stack() );
      add( values.spending->stack_react() );
      add( latest( values.pickups ) );
      add( latest( values.rays ) );
      add( since( values.meta->last_trigger_time() ) );
      add( values.ray_time->eval() );
      add( values.gcd_max->eval() );
    }
