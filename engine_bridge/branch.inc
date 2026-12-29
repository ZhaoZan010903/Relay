  // 仅 v2-training 安装。每个计入训练的迭代只接受一次显式动作替换。
  // 此表、迭代号、种子、参考动作均不进入策略输入，不推进任何随机流。
  struct branch_t
  {
    int ordinal = -1;
    int action = -1;
  };

  std::vector<branch_t> branch_plan;
  std::uint64_t branch_base = 0;
  int branch_next = 0;
  branch_t intervention{};
  int intervention_base_action = -1;

  static int branch_int( std::string_view s )
  {
    int value = -1;
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars( s.data(), end, value );
    if ( s.empty() || s.front() == '-' || parsed.ec != std::errc{} || parsed.ptr != end || value < 0 )
      throw std::runtime_error( "训练分支表需要非负十进制整数" );
    return value;
  }

  void load_branches( const std::string& actor_path, const std::string& trace_path, const std::string& summary_path )
  {
    namespace fs = std::filesystem;
    if ( !std::getenv( "RELAY_BRANCH_FILE" ) )
      return;
    const fs::path path( env( "RELAY_BRANCH_FILE" ) );
    if ( mode != mode_t::pure || temperature != 0 || std::getenv( "RELAY_DAGGER" ) ||
         trace_path.empty() || summary_path.empty() || !path.is_absolute() || !fs::is_regular_file( path ) )
      throw std::runtime_error( "训练分支需要纯策略、零温度、未设置 RELAY_DAGGER、轨迹、汇总和绝对路径动作表" );

    branch_base = number( "RELAY_PAIR_BASE", std::uint64_t{} );
    const int n = p.sim->iterations;
    if ( n <= 0 || branch_base < 2000001 || branch_base > 2999999 ||
         branch_base + static_cast<std::uint64_t>( n - 1 ) > 2999999 || p.sim->deterministic ||
         p.sim->target_error != 0 || p.sim->single_actor_batch )
      throw std::runtime_error( "训练分支仅接受训练种子 2000001 至 2999999 和固定迭代配对模式" );

    const std::array<fs::path, 5> files{ path, actor_path, trace_path, summary_path, env( "RELAY_PAIR_LOG" ) };
    for ( std::size_t i = 0; i < files.size(); ++i )
      for ( std::size_t j = i + 1; j < files.size(); ++j )
        if ( !files[ j ].empty() &&
             ( fs::weakly_canonical( fs::absolute( files[ i ] ) ) == fs::weakly_canonical( fs::absolute( files[ j ] ) ) ||
               ( fs::exists( files[ i ] ) && fs::exists( files[ j ] ) && fs::equivalent( files[ i ], files[ j ] ) ) ) )
          throw std::runtime_error( "训练分支的输入和输出文件不能重叠" );

    std::ifstream input( path, std::ios::binary );
    if ( !input )
      throw std::runtime_error( "无法读取训练分支表" );
    branch_plan.resize( static_cast<std::size_t>( n ) );
    branch_next = n == 1 ? 0 : 1;
    int remaining = n - branch_next;
    std::string line;
    while ( std::getline( input, line ) )
    {
      if ( !line.empty() && line.back() == '\r' )
        line.pop_back();
      std::string_view s( line );
      const auto a = s.find( '\t' );
      const auto b = s.rfind( '\t' );
      if ( a == b )
        throw std::runtime_error( "训练分支表每行应有三列，使用制表符分隔" );
      const int iteration = branch_int( s.substr( 0, a ) );
      const int ordinal = branch_int( s.substr( a + 1, b - a - 1 ) );
      const int action = branch_int( s.substr( b + 1 ) );
      if ( iteration < branch_next || iteration >= n || action >= relay_schema::a_default ||
           branch_plan[ iteration ].ordinal >= 0 )
        throw std::runtime_error( "训练分支表迭代编号重复、超界或动作编号无效" );
      branch_plan[ iteration ] = { ordinal, action };
      --remaining;
    }
    if ( input.bad() || remaining != 0 )
      throw std::runtime_error( "训练分支表读取出错或缺少迭代" );
  }

  void branch_begin()
  {
    intervention = {};
    intervention_base_action = -1;
    if ( branch_plan.empty() || !collecting )
      return;
    const int iter = p.sim->current_iteration;
    if ( iter != branch_next || iter < 0 || static_cast<std::size_t>( iter ) >= branch_plan.size() ||
         p.sim->seed != branch_base + static_cast<std::uint64_t>( iter ) )
      throw std::runtime_error( "训练分支迭代顺序或配对种子不符" );
    ++branch_next;
  }

  int branch_choose( int chosen, mask_t mask )
  {
    if ( branch_plan.empty() || !collecting )
      return chosen;
    const auto& entry = branch_plan[ p.sim->current_iteration ];
    if ( counters.decisions != static_cast<unsigned>( entry.ordinal ) )
      return chosen;
    if ( intervention.ordinal >= 0 || !( mask & bit( entry.action ) ) )
      throw std::runtime_error( "训练分支试图选择不可用动作或重复替换" );
    intervention = entry;
    intervention_base_action = chosen;
    return intervention.action;
  }
