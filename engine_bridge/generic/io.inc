  void open_logs()
  {
    namespace fs = std::filesystem;
    const std::array<std::string, 4> paths{
      env( "RELAY_TRACE" ), env( "RELAY_SUMMARY" ), env( "RELAY_GENERIC_EVENTS" ), env( "RELAY_GENERIC_CATALOG" )
    };
    std::array<std::ofstream*, 4> files{ &trace, &summary, &events, &catalog };
    if ( mode == "observe" && !paths[ 3 ].empty() )
      throw std::runtime_error( "动作目录需要示范或纯策略模式" );
    for ( unsigned i = 0; i < paths.size(); ++i )
    {
      if ( paths[ i ].empty() )
        continue;
      const auto path = fs::weakly_canonical( fs::absolute( paths[ i ] ) );
      if ( fs::exists( path ) || fs::is_symlink( fs::path( paths[ i ] ) ) )
        throw std::runtime_error( "通用版需使用新的输出路径 " + paths[ i ] );
      for ( unsigned j = 0; j < i; ++j )
        if ( !paths[ j ].empty() && fs::weakly_canonical( fs::absolute( paths[ j ] ) ) == path )
          throw std::runtime_error( "轨迹、汇总和审计文件需使用不同路径" );
      const auto paired = env( "RELAY_PAIR_LOG" );
      if ( !paired.empty() && fs::weakly_canonical( fs::absolute( paired ) ) == path )
        throw std::runtime_error( "通用版输出与团队记录重叠" );
    }
    for ( unsigned i = 0; i < paths.size(); ++i )
    {
      if ( paths[ i ].empty() )
        continue;
      files[ i ]->open( paths[ i ], std::ios::binary );
      if ( !*files[ i ] )
        throw std::runtime_error( "无法创建输出文件 " + paths[ i ] );
      files[ i ]->exceptions( std::ios::badbit | std::ios::failbit );
    }
    row.reserve( 8192 );
    if ( summary.is_open() )
    {
      summary << "iteration\tseed\tduration\tdamage\tdps\tdecisions\twait\tfixed\tdelegated\tfallback"
                 "\tforeground\toff_gcd\twhile_casting\tmode\tforced"
                 "\tspecialization\tschema_id\trouted\tpooling\tqueries\tsecondary\tblocked_poll\tchannel_options"
                 "\ttarget_routes\tsecondary_only";
      for ( auto name : spec.actions )
        summary << "\taction_" << name;
      for ( auto name : spec.actions )
        summary << "\tresolved_" << name;
      summary << '\n';
    }
    if ( events.is_open() )
      events << "iteration\ttime\tdecision\tkind\tevent\tid\tname\tprimary_slot\taction_slot\n";
    if ( catalog.is_open() )
    {
      catalog << "specialization\tschema_id\tid\tname\tpresent\tspell_id\ttype\tresource\tharmful\tchannel"
                 "\ttrigger_gcd\tbase_cast\toff_gcd\twhile_casting\n";
      for ( unsigned i = 0; i < spec.actions.size(); ++i )
      {
        const auto* a = i >= spec.direct_end() ? retarget : foreground[ i ];
        catalog << spec.name << '\t' << spec.schema_id << '\t' << i << '\t' << spec.actions[ i ] << '\t'
                << ( !i || a ) << '\t' << ( a ? a->id : 0 ) << '\t' << ( a ? static_cast<int>( a->type ) : 0 )
                << '\t' << ( a ? static_cast<int>( a->current_resource() ) : 0 ) << '\t' << ( a && a->harmful )
                << '\t' << ( a && a->channeled ) << '\t' << ( a ? a->trigger_gcd.total_seconds() : 0 )
                << '\t' << ( a ? a->base_execute_time.value().total_seconds() : 0 )
                << '\t' << ( off_gcd[ i ] != nullptr ) << '\t' << ( while_casting[ i ] != nullptr ) << '\n';
      }
      catalog.flush();
    }
  }

  template <typename T>
  void field( T value )
  {
    if ( !row.empty() )
      row.push_back( '\t' );
    if constexpr ( std::is_floating_point_v<T> )
    {
      if ( !std::isfinite( value ) )
        throw std::runtime_error( "出现非有限轨迹数值" );
      if ( value == 0 || value == 1 )
      {
        row.push_back( value == 0 ? '0' : '1' );
        return;
      }
    }
    char tmp[ 64 ];
    const auto result = std::to_chars( std::begin( tmp ), std::end( tmp ), value );
    if ( result.ec != std::errc{} )
      throw std::runtime_error( "无法格式化轨迹字段" );
    row.append( tmp, result.ptr );
  }

  void audit( std::string_view kind, execute_type et, const action_t* action, int chosen )
  {
    if ( !events.is_open() || !collecting )
      return;
    row.clear();
    field( p.sim->current_iteration );
    field( p.sim->current_time().total_seconds() );
    field( counts.decisions );
    row.push_back( '\t' );
    row += kind;
    field( static_cast<int>( et ) );
    field( chosen );
    row.push_back( '\t' );
    row += action ? action->name_str : "wait";
    field( target_slot( p.target ) );
    field( action ? target_slot( action->target ) : 0 );
    events << row << '\n';
  }

  void record( mask_t mask, int chosen, float logp )
  {
    if ( !trace.is_open() || !collecting )
      return;
    row = "step";
    field( p.sim->current_iteration );
    field( p.sim->current_time().total_seconds() );
    field( range::accumulate( p.sim->target_list, 0.0, &player_t::iteration_dmg_taken ) );
    field( mask );
    field( chosen );
    field( mode == "teacher" ? chosen : -1 );
    field( logp );
    for ( unsigned i = 0; i < spec.width; ++i )
      field( x[ i ] );
    trace << row << '\n';
  }

  void end()
  {
    started = false;
    if ( !collecting )
      return;
    collecting = false;
    const double duration = p.composite_active_time().total_seconds();
    const double damage = range::accumulate( p.pet_list, p.iteration_dmg, &player_t::iteration_dmg );
    if ( trace.is_open() )
    {
      row = "end";
      field( p.sim->current_iteration );
      field( duration );
      field( damage );
      trace << row << '\n';
      trace.flush();
    }
    if ( events.is_open() )
      events.flush();
    if ( summary.is_open() )
    {
      row.clear();
      field( p.sim->current_iteration );
      field( p.sim->seed );
      field( duration );
      field( damage );
      field( duration > 0 ? damage / duration : 0.0 );
      field( counts.decisions );
      field( counts.selected[ 0 ] );
      field( counts.fixed );
      field( counts.delegated );
      field( counts.fallback );
      for ( auto n : counts.opportunities )
        field( n );
      row.push_back( '\t' );
      row += mode;
      field( counts.forced );
      row.push_back( '\t' );
      row += spec.name;
      field( spec.schema_id );
      field( counts.routed );
      field( counts.pooling );
      field( counts.queries );
      field( counts.secondary );
      field( counts.blocked_poll );
      field( channel_options );
      field( counts.target_routes );
      field( counts.secondary_only );
      for ( unsigned i = 0; i < spec.actions.size(); ++i )
        field( counts.selected[ i ] );
      for ( unsigned i = 0; i < spec.actions.size(); ++i )
        field( counts.selected[ i ] );
      summary << row << '\n';
      summary.flush();
    }
  }
