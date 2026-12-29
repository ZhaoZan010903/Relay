// 包含在 sc_rogue.cpp 的匿名命名空间中。这里只做决策，不执行技能或推进模拟时钟。
struct relay_agent_t
{
  using mask_t = std::uint64_t;
  using observation_t = std::array<float, relay_schema::features>;
  enum class mode_t { observe, teacher, pure, mixed };

  rogue_t& p;
  mode_t mode;
  std::string mode_name;
  combat_ai::Policy policy;
  float temperature = 0;
  std::uint64_t policy_seed = 1;
  std::mt19937_64 policy_rng;
  bool dagger = false;
  bool inside = false;
  bool collecting = false;
  std::ofstream trace, summary;
  std::string row;
  action_priority_list_t utility;
  using skills_t = std::array<action_t*, relay_schema::a_default>;
  skills_t direct{}, during_gcd{}, during_cast{};
  std::unique_ptr<expr_t> swing_mh, swing_oh;
  std::array<const action_priority_list_t*, relay_schema::actions> variants{};
  mask_t variant_mask = 0;

  struct counters_t
  {
    unsigned decisions = 0, waits = 0, fixed = 0, delegated = 0, forced = 0;
    std::array<unsigned, 3> opportunities{};
    std::array<unsigned, relay_schema::actions> choices{};
    std::array<unsigned, relay_schema::a_default> resolved{};
  } counters;

  static std::string env( const char* name )
  {
    const char* val = std::getenv( name );
    return val ? val : "";
  }

  template <typename T>
  static T number( const char* name, T fallback )
  {
    const std::string value = env( name );
    if ( value.empty() )
      return fallback;
    T parsed{};
    const auto result = std::from_chars( value.data(), value.data() + value.size(), parsed );
    if ( result.ec != std::errc{} || result.ptr != value.data() + value.size() )
      throw std::runtime_error( std::string( "无效的数值参数 " ) + name );
    return parsed;
  }

  static std::unique_ptr<relay_agent_t> make( rogue_t& actor )
  {
    const auto mode = env( "RELAY_MODE" );
    if ( mode.empty() || mode == "off" )
    {
      if ( mode.empty() && ( !env( "RELAY_POLICY" ).empty() || !env( "RELAY_TRACE" ).empty() ||
                              !env( "RELAY_SUMMARY" ).empty() ) )
        throw std::runtime_error( "使用决策桥请显式指定 RELAY_MODE" );
      return nullptr;
    }
    return std::make_unique<relay_agent_t>( actor, mode );
  }

  static constexpr mask_t bit( int index ) { return mask_t{ 1 } << index; }

  static int skill_id( const action_t* action )
  {
    if ( !action )
      return relay_schema::a_wait;
    for ( int i = 1; i < relay_schema::a_default; ++i )
      if ( action->name_str == relay_schema::names[ i ] )
        return i;
    return -1;
  }

  // 只保留该配置中固定的潜行、种族、物品和药水步骤。绝不借此执行职业输出技能。
  static bool utility_entry( const action_t* action )
  {
    if ( action->type == ACTION_VARIABLE )
      return action->signature_str.starts_with( "variable,name=racial_sync," );
    if ( action->type == ACTION_CALL )
    {
      const auto* list = static_cast<const call_action_list_t*>( action )->alist;
      return list && ( list->name_str == "race" || list->name_str == "item" );
    }
    return action->name_str == "stealth" || action->name_str == "auto_attack";
  }

  static bool fixed_action( const action_t* action )
  {
    if ( !action )
      return false;
    const auto& name = action->name_str;
    if ( name == "stealth" || name == "auto_attack" )
      return true;
    if ( !action->action_list )
      return false;
    if ( action->action_list->name_str == "item" )
      return name == "potion" || name == "use_items" || name == "use_item" || name.starts_with( "use_item_" );
    if ( action->action_list->name_str == "race" )
      return name == "blood_fury" || name == "berserking" || name == "fireblood" ||
             name == "ancestral_call" || name.starts_with( "invoke_external_buff" );
    return false;
  }

  void bind_actions()
  {
    using namespace relay_schema;
    const auto* base = p.default_action_list;
    if ( !base || base->name_str != "default" || p.enable_spell_queue || p.one_button_mode || base->random )
      throw std::runtime_error( "决策桥需要默认动作列表，不支持强制队列、随机列表或一键辅助" );
    // 直接调用 SimC 公共 APL 表达式，不预测白字攻击结果或触发概率。
    swing_mh = p.create_expression( "swing.mh.remains" );
    swing_oh = p.create_expression( "swing.oh.remains" );
    if ( !swing_mh || !swing_oh )
      throw std::runtime_error( "当前引擎不提供主副手平砍计时表达式" );

    // 使用同一个 SimC 动作实例，保留技能消耗、天赋替换、队列延迟和目标验证。
    for ( auto* action : p.action_list )
    {
      if ( !action->action_list || action->background || action->sequence ||
           action->type == ACTION_VARIABLE || action->type == ACTION_CALL ||
           action->action_list->name_str == "precombat" || action->action_list->name_str.starts_with( "relay" ) )
        continue;
      const int id = skill_id( action );
      if ( id <= 0 )
        continue;
      if ( action->target_if_mode != action_t::TARGET_IF_NONE || action->option.cycle_targets ||
           action->option.cycle_players || action->option.target_number || action->sync_action ||
           action->line_cooldown->duration != 0_ms ||
           action->option.moving != -1 || action->option.wait_on_ready == 1 || action->action_skill != 1 )
        throw std::runtime_error( "配置使用了未支持的技能选项 " + action->signature_str );
      // 同一技能可以在 APL 中出现多次，只有显式启用的行能参与额外轮询。
      if ( !direct[ id ] )
        direct[ id ] = action;
      if ( !during_gcd[ id ] && action->trigger_gcd == 0_ms && action->use_off_gcd )
        during_gcd[ id ] = action;
      if ( !during_cast[ id ] && action->use_while_casting && action->usable_while_casting )
        during_cast[ id ] = action;
    }
    if ( !direct[ a_shadowstrike ] || !direct[ a_shuriken_storm ] || !direct[ a_eviscerate ] ||
         !direct[ a_shadow_dance ] || !direct[ a_vanish ] )
      throw std::runtime_error( "配置缺少敏锐潜行者核心技能" );

    utility.internal_id = base->internal_id;
    utility.internal_id_mask = base->internal_id_mask;
    const auto select_fixed = []( const auto& source, auto& dest ) {
      std::copy_if( source.begin(), source.end(), std::back_inserter( dest ), utility_entry );
    };
    select_fixed( base->foreground_action_list, utility.foreground_action_list );
    select_fixed( base->off_gcd_actions, utility.off_gcd_actions );
    select_fixed( base->cast_while_casting_actions, utility.cast_while_casting_actions );

    if ( mode == mode_t::mixed )
    {
      for ( int i = a_default; i < relay_schema::actions; ++i )
      {
        const auto* apl = p.find_action_priority_list( names[ i ] );
        if ( apl && !apl->foreground_action_list.empty() )
        {
          variants[ i ] = apl;
          variant_mask |= bit( i );
        }
      }
      if ( !( variant_mask & bit( a_default ) ) || std::popcount( variant_mask ) < 2 )
        throw std::runtime_error( "混合策略需要默认列表和至少一个命名列表 relay1 至 relay8" );
    }
  }

  explicit relay_agent_t( rogue_t& actor, std::string input_mode ) :
    p( actor ), mode_name( std::move( input_mode ) ), utility( "relay_fixed", &actor )
  {
    if ( p.specialization() != ROGUE_SUBTLETY || p.sim->threads != 1 || p.sim->player_no_pet_list.size() != 1 )
      throw std::runtime_error( "决策桥限单个敏锐潜行者并需要 threads=1" );
    if ( mode_name == "pure" )
      mode = mode_t::pure;
    else if ( mode_name == "mixed" )
      mode = mode_t::mixed;
    else if ( mode_name == "teacher" )
      mode = mode_t::teacher;
    else if ( mode_name == "observe" )
      mode = mode_t::observe;
    else
      throw std::runtime_error( "RELAY_MODE 应为 off、observe、teacher、pure 或 mixed" );

    const std::string actor_path = env( "RELAY_POLICY" );
    const std::string trace_path = env( "RELAY_TRACE" );
    const std::string summary_path = env( "RELAY_SUMMARY" );
    if ( !trace_path.empty() && trace_path == summary_path )
      throw std::runtime_error( "轨迹和汇总需使用不同路径" );
    if ( mode == mode_t::pure || mode == mode_t::mixed )
    {
      if ( actor_path.empty() || actor_path == trace_path || actor_path == summary_path )
        throw std::runtime_error( "请单独指定 RELAY_POLICY 模型路径" );
      std::string error;
      if ( !policy.load( actor_path, error ) )
        throw std::runtime_error( "RELAY_POLICY 加载失败 " + error );
      if ( policy.num_features() != relay_schema::features || policy.num_actions() != relay_schema::actions ||
           policy.schema_id() != relay_schema::id || policy.mixed() != ( mode == mode_t::mixed ) )
        throw std::runtime_error( "RELAY_POLICY 字段或策略模式不匹配" );
      temperature = number( "RELAY_TEMPERATURE", 0.0f );
      if ( !std::isfinite( temperature ) || temperature < 0 )
        throw std::runtime_error( "RELAY_TEMPERATURE 应为非负有限数" );
      policy_seed = number( "RELAY_SEED", std::uint64_t{ 1 } );
      const auto label = number( "RELAY_DAGGER", 0u );
      if ( label > 1 || ( label && ( mode != mode_t::pure || trace_path.empty() ) ) )
        throw std::runtime_error( "RELAY_DAGGER=1 仅适用于纯策略轨迹" );
      dagger = label != 0;
    }
    else if ( !actor_path.empty() )
      throw std::runtime_error( "示范和观察模式不加载模型" );
    if ( mode != mode_t::observe )
      bind_actions();

    const auto open = []( std::ofstream& stream, const std::string& path ) {
      if ( path.empty() )
        return;
      stream.open( path, std::ios::binary | std::ios::trunc );
      if ( !stream )
        throw std::runtime_error( "无法创建文件 " + path );
      stream.exceptions( std::ios::failbit | std::ios::badbit );
    };
    open( trace, trace_path );
    open( summary, summary_path );
    row.reserve( 4096 );
    if ( summary.is_open() )
    {
      summary << "iteration\tseed\tduration\tdamage\tdps\tdecisions\twait\tfixed\tdelegated\tfallback"
                 "\tforeground\toff_gcd\twhile_casting\tmode\tforced";
      for ( const auto name : relay_schema::names )
        summary << "\taction_" << name;
      for ( int i = 0; i < relay_schema::a_default; ++i )
        summary << "\tresolved_" << relay_schema::names[ i ];
      summary << '\n';
    }
  }

  void begin()
  {
    counters = {};
    collecting = p.sim->iterations == 1 || p.sim->current_iteration >= 1;
    // 采样流单独初始化，不读取模拟器随机数或伤害结果。
    if ( temperature > 0 )
      policy_rng.seed( policy_seed + static_cast<std::uint64_t>( p.sim->current_iteration ) );
  }

  // 每场终值与 player_collected_data_t::collect_data 的 compound_dmg 一致。
  double damage() const { return range::accumulate( p.pet_list, p.iteration_dmg, &player_t::iteration_dmg ); }

  template <typename T>
  void field( T value )
  {
    if ( !row.empty() )
      row += '\t';
    if constexpr ( std::is_floating_point_v<T> )
    {
      if ( value == 0 || value == 1 )
      {
        row += value == 0 ? '0' : '1';
        return;
      }
    }
    char tmp[ 64 ];
    const auto r = std::to_chars( std::begin( tmp ), std::end( tmp ), value );
    if ( r.ec != std::errc{} )
      throw std::runtime_error( "无法格式化轨迹字段" );
    row.append( tmp, r.ptr );
  }

  void end()
  {
    if ( !collecting )
      return;
    const auto duration = p.composite_active_time().total_seconds();
    const auto dealt = damage();
    if ( trace.is_open() )
    {
      row = "end";
      field( p.sim->current_iteration );
      field( duration );
      field( dealt );
      trace << row << '\n';
      trace.flush();
    }
    if ( summary.is_open() )
    {
      row.clear();
      field( p.sim->current_iteration );
      field( p.sim->seed );
      field( duration );
      field( dealt );
      field( duration > 0 ? dealt / duration : 0.0 );
      field( counters.decisions );
      field( counters.waits );
      field( counters.fixed );
      field( counters.delegated );
      field( 0 ); // 无静默回退。模型出错时整次运行失败。
      for ( const auto n : counters.opportunities )
        field( n );
      row += '\t';
      row += mode_name;
      field( counters.forced );
      for ( const auto n : counters.choices )
        field( n );
      for ( const auto n : counters.resolved )
        field( n );
      summary << row << '\n';
      summary.flush();
    }
    collecting = false;
  }

  // 与固定版本 action_t::action_ready 同步，仅省略 APL 的 if 表达式。
  // 同步动作、循环目标等可改变目标或引入额外决策的选项在绑定时已拒绝。
  bool legal( action_t* a, execute_type et ) const
  {
    if ( !a || a->background )
      return false;
    if ( et != execute_type::FOREGROUND && p.queueing && p.queueing->internal_id == a->internal_id )
      return false;
    if ( et == execute_type::OFF_GCD && ( a->trigger_gcd != 0_ms || !a->usable_during_current_gcd() ) )
      return false;
    if ( et == execute_type::CAST_WHILE_CASTING && !a->usable_during_current_cast() )
      return false;
    // 先检查消耗，避免额外的 ready 查询重复记入资源不足统计。
    if ( !a->cost_affordable() || !a->ready() || !a->select_target() ||
         !a->has_movement_directionality() || a->line_cooldown->down() )
      return false;
    return a->cooldown_allow_casting_success ||
           !( ( p.last_foreground_action == a && a->time_to_execute > 0_ms ) || p.executing == a );
  }

  const skills_t& candidates( execute_type et ) const
  {
    if ( et == execute_type::OFF_GCD )
      return during_gcd;
    if ( et == execute_type::CAST_WHILE_CASTING )
      return during_cast;
    return direct;
  }

  mask_t legal_skills( execute_type et ) const
  {
    if ( p.current.skill != 1 || p.current.skill_debuff != 0 )
      throw std::runtime_error( "决策桥不支持额外的随机技能失误" );
    mask_t mask = bit( relay_schema::a_wait );
    const auto& available = candidates( et );
    for ( int i = 1; i < relay_schema::a_default; ++i )
      if ( legal( available[ i ], et ) )
        mask |= bit( i );
    return mask;
  }

  static void add_buff( observation_t& x, int i, const buff_t* buff )
  {
    const int n = buff ? buff->check() : 0;
    x[ i ] = static_cast<float>( n > 0 );
    x[ i + 1 ] = static_cast<float>( n );
    x[ i + 2 ] = n ? static_cast<float>( std::clamp( buff->remains().total_seconds(), 0.0, 600.0 ) ) : 0;
  }

  static void add_cd( observation_t& x, int i, const cooldown_t* cd, const action_t* ability )
  {
    if ( !cd || !ability )
      return;
    x[ i ] = static_cast<float>( cd->up() );
    x[ i + 1 ] = static_cast<float>( cd->remains().total_seconds() );
    x[ i + 2 ] = static_cast<float>( cd->charges_fractional() );
    x[ i + 3 ] = cd->charges > 1 ? static_cast<float>( cd->current_charge_remains().total_seconds() ) : x[ i + 1 ];
    x[ i + 4 ] = static_cast<float>( cooldown_t::cooldown_duration( cd ).total_seconds() );
  }

  observation_t state( execute_type et, mask_t skills ) const
  {
    using namespace relay_schema;
    observation_t x{};
    const auto& b = p.buffs;
    const auto& cd = p.cooldowns;
    const auto& talents = p.talent;
    const auto* td = p.target ? p.find_target_data( p.target ) : nullptr;
    const auto elapsed = p.sim->current_time().total_seconds();
    // 只使用已公布的场景时长。时长有波动时不读取实际终止时间。
    const double remaining = std::max( 0.0, p.sim->max_time.total_seconds() - elapsed );
    const int targets = static_cast<int>( p.sim->target_non_sleeping_list.size() );
    const double energy = p.resources.current[ RESOURCE_ENERGY ];
    const double regen = p.resource_regen_per_second( RESOURCE_ENERGY );
    const double deficit = p.resources.max[ RESOURCE_ENERGY ] - energy;
    const double cp = p.current_cp();
    const double max_spend = p.consume_cp_max();

    x[ f_elapsed ] = static_cast<float>( elapsed );
    x[ f_fight_remains ] = static_cast<float>( remaining );
    x[ f_fixed_duration ] = p.sim->fixed_time && p.sim->vary_combat_length == 0;
    constexpr std::array<int, 9> thresholds{ 1, 2, 3, 5, 8, 10, 14, 20, 30 };
    for ( std::size_t i = 0; i < thresholds.size(); ++i )
      x[ f_fight_le_1 + i ] = remaining <= thresholds[ i ];
    x[ f_off_gcd ] = et == execute_type::OFF_GCD;
    x[ f_while_casting ] = et == execute_type::CAST_WHILE_CASTING;
    x[ f_gcd_remains ] = static_cast<float>( std::max( 0.0, ( p.gcd_ready - p.sim->current_time() ).total_seconds() ) );
    x[ f_in_combat ] = p.in_combat;
    x[ f_moving ] = p.is_moving();
    x[ f_targets ] = static_cast<float>( targets );
    for ( int i = 1; i <= 5; ++i )
      x[ f_targets_1 + i - 1 ] = targets == i;
    x[ f_targets_6plus ] = targets >= 6;
    x[ f_energy ] = static_cast<float>( energy );
    x[ f_energy_deficit ] = static_cast<float>( deficit );
    x[ f_energy_regen ] = static_cast<float>( regen );
    x[ f_energy_time_to_max ] = regen > 0 ? static_cast<float>( deficit / regen ) : 0;
    for ( int i = 1; i <= 10; ++i )
      x[ f_energy_ge_10 + i - 1 ] = energy >= 10 * i;
    x[ f_energy_gt_60 ] = energy > 60;
    x[ f_cp ] = static_cast<float>( cp );
    x[ f_cp_effective ] = static_cast<float>( p.current_effective_cp() );
    x[ f_cp_max_spend ] = static_cast<float>( max_spend );
    x[ f_cp_deficit ] = static_cast<float>( p.resources.max[ RESOURCE_COMBO_POINT ] - cp );
    x[ f_cp_ge_max_minus_1 ] = cp >= max_spend - 1;
    x[ f_cp_at_max ] = cp >= max_spend;
    for ( int i = 0; i <= 8; ++i )
      x[ f_cp_0 + i ] = cp == i;
    x[ f_stealth_ready ] = p.stealthed( STEALTH_STANCE, true );
    for ( const auto* buff : b.supercharger )
      x[ f_supercharge_count ] += buff->check() > 0;
    x[ f_shadow_techniques_ge_5 ] = b.shadow_techniques->check() >= 5;
    x[ f_lingering_shadow_ge_35 ] = b.lingering_shadow->check() >= 35;

    add_buff( x, f_stealth_up, b.stealth );
    add_buff( x, f_vanish_up, b.vanish );
    add_buff( x, f_subterfuge_up, b.subterfuge );
    add_buff( x, f_shadow_dance_up, b.shadow_dance );
    add_buff( x, f_shadow_blades_up, b.shadow_blades );
    add_buff( x, f_slice_and_dice_up, b.slice_and_dice );
    add_buff( x, f_ancient_arts_up, b.ancient_arts );
    add_buff( x, f_premeditation_up, b.premeditation );
    add_buff( x, f_shadow_techniques_up, b.shadow_techniques );
    add_buff( x, f_lingering_shadow_up, b.lingering_shadow );
    add_buff( x, f_darkest_night_up, b.darkest_night );
    add_buff( x, f_find_weakness_up, b.find_weakness );
    add_buff( x, f_the_rotten_up, b.the_rotten );
    add_buff( x, f_master_of_shadows_up, b.master_of_shadows );
    add_buff( x, f_shadow_focus_up, b.shadow_focus );
    add_buff( x, f_the_first_dance_up, b.the_first_dance );
    add_buff( x, f_flawless_form_up, b.flawless_form );
    add_buff( x, f_escalating_blade_up, b.escalating_blade );
    add_buff( x, f_silent_storm_up, b.silent_storm );
    add_buff( x, f_deathstalkers_mark_up, td ? td->debuffs.deathstalkers_mark : nullptr );
    add_buff( x, f_fazed_up, td ? td->debuffs.fazed : nullptr );
    add_buff( x, f_bloodlust_up, p.player_t::buffs.bloodlust );
    add_buff( x, f_supercharge_1_up, b.supercharger.empty() ? nullptr : b.supercharger.front() );
    add_buff( x, f_supercharge_2_up, b.supercharger.size() > 1 ? b.supercharger[ 1 ] : nullptr );
    add_buff( x, f_cold_blood_up, b.cold_blood );
    add_buff( x, f_lingering_darkness_up, b.lingering_darkness );
    add_buff( x, f_unshakeable_drive_up, b.unshakeable_drive );
    add_buff( x, f_momentum_of_despair_up, b.momentum_of_despair );
    add_buff( x, f_symbolic_victory_up, b.symbolic_victory );
    add_buff( x, f_cloud_cover_up, b.cloud_cover );
    add_buff( x, f_disorienting_strikes_up, b.disorienting_strikes );
    add_buff( x, f_echoing_reprimand_up, b.echoing_reprimand );
    add_buff( x, f_acrobatic_strikes_up, b.acrobatic_strikes );

    // 未启动平砍时，SimC 用 9999 作为哨兵。拆出 active 位，避免它主导归一化。
    const double mh = swing_mh->eval();
    const double oh = swing_oh->eval();
    x[ f_swing_mh_active ] = mh != 9999;
    x[ f_swing_oh_active ] = oh != 9999;
    x[ f_swing_mh_remains ] = mh == 9999 ? 0 : static_cast<float>( mh );
    x[ f_swing_oh_remains ] = oh == 9999 ? 0 : static_cast<float>( oh );

    add_cd( x, f_cd_shadow_dance_ready, cd.shadow_dance, direct[ a_shadow_dance ] );
    add_cd( x, f_cd_shadow_blades_ready, cd.shadow_blades, direct[ a_shadow_blades ] );
    add_cd( x, f_cd_goremaws_bite_ready, cd.goremaws_bite, direct[ a_goremaws_bite ] );
    add_cd( x, f_cd_vanish_ready, cd.vanish, direct[ a_vanish ] );
    add_cd( x, f_cd_secret_technique_ready, cd.secret_technique, direct[ a_secret_technique ] );
    x[ f_cd_secret_technique_ge_3 ] = direct[ a_secret_technique ] && cd.secret_technique->remains() >= 3_s;
    x[ f_cd_secret_technique_le_2 ] = direct[ a_secret_technique ] && cd.secret_technique->remains() <= 2_s;
    x[ f_cd_shadow_dance_ge_1_8 ] = direct[ a_shadow_dance ] && cd.shadow_dance->charges_fractional() >= 1.8;
    x[ f_agility ] = static_cast<float>( p.cache.agility() );
    x[ f_crit ] = static_cast<float>( p.cache.attack_crit_chance() );
    x[ f_mastery ] = static_cast<float>( p.cache.mastery_value() );
    x[ f_haste ] = static_cast<float>( 1.0 / p.cache.attack_haste() - 1.0 );
    x[ f_versatility ] = static_cast<float>( p.cache.damage_versatility() );
    x[ f_potion_used ] = p.potion_used;
    x[ f_talent_unseen_blade ] = talents.trickster.unseen_blade->ok();
    x[ f_talent_deathstalkers_mark ] = talents.deathstalker.deathstalkers_mark->ok();
    x[ f_talent_ancient_arts_3 ] = talents.subtlety.ancient_arts_3->ok();
    x[ f_talent_potent_powder ] = talents.subtlety.potent_powder->ok();
    x[ f_talent_gloomblade ] = talents.subtlety.gloomblade->ok();
    x[ f_talent_supercharger ] = talents.rogue.supercharger->ok();
    x[ f_talent_coup_de_grace ] = talents.trickster.coup_de_grace->ok();
    x[ f_talent_shadow_blades ] = talents.subtlety.shadow_blades->ok();
    x[ f_talent_goremaws_bite ] = talents.subtlety.goremaws_bite->ok();
    x[ f_talent_death_perception ] = talents.subtlety.death_perception->ok();
    x[ f_set_mid2_2pc ] = p.set_bonuses.mid2_subtlety_2pc->ok();
    x[ f_set_mid2_4pc ] = p.set_bonuses.mid2_subtlety_4pc->ok();
    x[ f_priority_rotation ] = p.options.priority_rotation;

    const int prev = p.prev_gcd_actions.empty() ? -1 : skill_id( p.prev_gcd_actions.back() );
    const int prev_off = p.off_gcdactions.empty() ? -1 : skill_id( p.off_gcdactions.back() );
    for ( int i = 1; i < a_default; ++i )
    {
      x[ f_last_gcd_shadowstrike + i - 1 ] = prev == i;
      x[ f_last_off_gcd_shadowstrike + i - 1 ] = prev_off == i;
      x[ f_legal_shadowstrike + i - 1 ] = ( skills & bit( i ) ) != 0;
      const auto* ability = direct[ i ];
      if ( ability && ability->current_resource() == RESOURCE_ENERGY )
        x[ f_energy_cost_shadowstrike + i - 1 ] = static_cast<float>( ability->cost() );
    }
    return x;
  }

  void record( const observation_t& x, mask_t mask, int chosen, int label, float logp )
  {
    if ( !trace.is_open() || !collecting )
      return;
    row = "step";
    field( p.sim->current_iteration );
    field( p.sim->current_time().total_seconds() );
    // 玩家伤害只在场次收尾时归并。单角色战斗中按目标累计当前已承受的实际伤害。
    field( range::accumulate( p.sim->target_list, 0.0, &player_t::iteration_dmg_taken ) );
    field( mask );
    field( chosen );
    field( label );
    field( logp );
    for ( const auto value : x )
    {
      if ( !std::isfinite( value ) )
        throw std::runtime_error( "轨迹包含非有限特征" );
      field( value );
    }
    trace << row << '\n';
  }

  action_t* native( const action_priority_list_t& list, execute_type et )
  {
    p.visited_apls_ = 0;
    return p.player_t::select_action( list, et, nullptr );
  }

  int checked_label( const action_t* action, mask_t mask, execute_type et ) const
  {
    const int label = skill_id( action );
    if ( label < 0 )
      throw std::runtime_error( "示范动作超出可控技能范围 " + action->name_str );
    if ( mask & bit( label ) )
      return label;
    // 特殊轮询中，已排队或来不及执行的动作会由原生事件忽略。
    if ( et != execute_type::FOREGROUND &&
         ( ( p.queueing && p.queueing->internal_id == action->internal_id ) ||
           ( et == execute_type::OFF_GCD && !action->usable_during_current_gcd() ) ||
           ( et == execute_type::CAST_WHILE_CASTING && !action->usable_during_current_cast() ) ) )
      return relay_schema::a_wait;
    throw std::runtime_error( "示范技能未通过可用性检查 " + action->name_str );
  }

  action_t* decide( const action_priority_list_t& list, execute_type et )
  {
    if ( &list != p.default_action_list )
      throw std::runtime_error( "决策桥不支持切换根动作列表" );
    action_t* result = nullptr;
    if ( mode == mode_t::teacher )
    {
      result = native( list, et );
      if ( fixed_action( result ) )
      {
        ++counters.fixed;
        return result;
      }
    }
    else if ( mode == mode_t::pure )
    {
      // 纯策略只允许原样复用公共物品、种族和潜行步骤。这里不会遍历输出列表。
      if ( auto* fixed = native( utility, et ) )
      {
        if ( !fixed_action( fixed ) )
          throw std::runtime_error( "固定列表含未授权动作 " + fixed->name_str );
        ++counters.fixed;
        return fixed;
      }
    }

    const auto skills = legal_skills( et );
    const auto mask = mode == mode_t::mixed ? variant_mask : skills;
    const auto x = state( et, skills );
    float logp = 0;
    int label = -1;
    int chosen;
    if ( mode == mode_t::teacher )
    {
      chosen = label = checked_label( result, skills, et );
    }
    else
    {
      const auto uniform = temperature > 0 ? std::generate_canonical<double, 53>( policy_rng ) : 0;
      chosen = policy.choose( x, mask, temperature, uniform, &logp );
      if ( chosen < 0 || chosen >= relay_schema::actions || !( mask & bit( chosen ) ) || !std::isfinite( logp ) )
        throw std::runtime_error( "策略返回无效动作或概率" );
      if ( mode == mode_t::mixed )
      {
        result = native( *variants[ chosen ], et );
        ++counters.delegated;
      }
      else
      {
        // 选择完成以后才可选地生成训练标签。标签绝不参与状态或可用性判断。
        if ( dagger && collecting )
          label = checked_label( native( list, et ), skills, et );
        result = candidates( et )[ chosen ]; // 下标 0 为空，走 SimC 的资源阈值和等待事件。
        if ( result && result->action_list )
          result->action_list->used = true;
      }
    }
    ++counters.decisions;
    counters.forced += std::has_single_bit( mask );
    ++counters.opportunities[ static_cast<unsigned>( et ) ];
    ++counters.choices[ chosen ];
    const int resolved = mode == mode_t::mixed ? skill_id( result ) : chosen;
    if ( resolved >= 0 )
      ++counters.resolved[ resolved ];
    if ( resolved == relay_schema::a_wait )
      ++counters.waits;
    record( x, mask, chosen, label, logp );
    return result;
  }
};

action_t* rogue_t::select_action( const action_priority_list_t& list, execute_type et, const action_t* context )
{
  // 只有最外层的真实决策进入策略。递归子列表和带 context 的条件查询沿用原实现。
  if ( !relay || relay->mode == relay_agent_t::mode_t::observe || relay->inside || context )
    return player_t::select_action( list, et, context );
  relay->inside = true;
  auto* selected = relay->decide( list, et );
  relay->inside = false;
  return selected;
}

void rogue_t::datacollection_end()
{
  player_t::datacollection_end();
  if ( relay )
    relay->end();
}
