      if ( spec.name == "demon_hunter_devourer" )
      {
        // 由固定 APL 的同名技能实例提供只读表达式。没有读取条件或后续动作。
        devourer = std::make_unique<devourer_reads_t>();
        auto& values = *devourer;
        auto* reap = p.find_action( "reap" );
        auto* ray = p.find_action( "void_ray" );
        if ( !reap || !ray || !p.find_action( "soul_immolation" ) )
          throw std::runtime_error( "吞噬缺少标准技能实例" );
        values.souls = p.create_expression( "soul_fragments" );
        values.consumed = reap->create_expression( "souls_consumed" );
        values.base_drain = p.create_expression( "void_metamorphosis_base_drain_ps" );
        values.ray_time = ray->create_expression( "execute_time" );
        values.gcd_max = ray->create_expression( "gcd.max" );
        // 和 action.<名称>.last_used 一样，所有同名动作共用最近一次执行时刻。
        for ( const auto* action : p.action_list )
        {
          if ( action->name_str == "pick_up_fragment" )
            values.pickups.push_back( action );
          if ( action->name_str == "void_ray" )
            values.rays.push_back( action );
        }
        values.maximum = buff_t::find( &p, "void_metamorphosis_stack" );
        values.spending = buff_t::find( &p, "voidfall_spending" );
        values.meta = buff_t::find( &p, "metamorphosis" );
        if ( !values.souls || !values.consumed || !values.base_drain || !values.ray_time ||
             !values.gcd_max || values.pickups.empty() || values.rays.empty() ||
             !values.maximum || !values.spending || !values.meta )
          throw std::runtime_error( "吞噬原生观测依赖未绑定" );
      }
