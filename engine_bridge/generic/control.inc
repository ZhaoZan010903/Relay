  static std::string_view keyword( const action_t& a )
  {
    const std::string_view line( a.signature_str );
    return line.substr( 0, line.find( ',' ) );
  }

  int id_for( const action_t* action ) const
  {
    const auto found = ids.find( action );
    return found == ids.end() ? -1 : static_cast<int>( found->second );
  }

  bool is_fixed( const action_t* action ) const
  {
    const auto found = projected.find( action );
    return found != projected.end() && found->second == op_t::fixed;
  }

  static bool wait_step( std::string_view key )
  {
    return key == "pool_resource" || key == "wait" || key == "wait_until_ready" || key == "wait_for_cooldown";
  }

  static unsigned restrictions( const action_t& a )
  {
    return ( a.option.moving != -1 ? 8u : 0u ) + ( a.line_cooldown->duration != 0_ms ? 4u : 0u ) +
           ( a.option.cycle_targets ? 2u : 0u ) + ( a.target_if_mode != action_t::TARGET_IF_NONE ? 1u : 0u );
  }

  static void prefer( action_t*& slot, action_t* candidate )
  {
    if ( !slot || restrictions( *candidate ) < restrictions( *slot ) )
      slot = candidate;
  }

  // 死亡骑士的替代技能在触发增益生效时会自行调用子动作的 action_ready()。
  // 仅识别原版 set_replacement_action 明确登记的替代技能，保留所有被动触发。
  action_t* replacement( action_t& parent ) const
  {
    if ( p.specialization() != DEATH_KNIGHT_FROST && p.specialization() != DEATH_KNIGHT_UNHOLY )
      return nullptr;
    for ( auto* child : parent.child_action )
    {
      const auto& key = child->name_str;
      if ( key == "chosen_of_frostbrood" || key == "blightfall" || key == "necrotic_coil" ||
           key == "graveyard" || key == "festering_scythe" || key == "frostbane" || key == "vampiric_strike" )
        return child;
    }
    return nullptr;
  }

  void bind()
  {
    if ( p.enable_spell_queue || p.one_button_mode || !p.default_action_list ||
         p.default_action_list->name_str != "default" || p.use_blizzard_action_list )
      throw std::runtime_error( "通用决策桥不支持强制技能队列、一键辅助或非默认根列表" );
    for ( const auto* list : p.action_priority_list )
      if ( list->random )
        throw std::runtime_error( "不支持随机动作列表" );
    const auto* stack = p.find_action_priority_list( "zz_generic_target" );
    if ( !stack || stack->foreground_action_list.size() != 1 )
      throw std::runtime_error( "缺少原生切换目标动作" );
    retarget = stack->foreground_action_list.front();
    if ( retarget->background || !retarget->quiet || retarget->trigger_gcd != 0_ms ||
         retarget->name_str != "retarget" || retarget->signature_str != "retarget" ||
         retarget->use_off_gcd || retarget->use_while_casting )
      throw std::runtime_error( "原生切换目标的配置发生变化" );
    for ( auto* action : p.action_list )
    {
      if ( !action->action_list || !action->signature || action == retarget ||
           action->action_list->name_str == "precombat" || action->background )
        continue;
      const auto name = keyword( *action );
      const auto rule = std::find_if( spec.projection.begin(), spec.projection.end(), [&]( const rule_t& r ) {
        return r.list == action->action_list->name_str && r.line == action->signature_str;
      } );
      if ( rule != spec.projection.end() )
      {
        projected.emplace( action, rule->op );
        continue;
      }
      if ( std::find( spec.fixed.begin(), spec.fixed.end(), name ) != spec.fixed.end() )
        throw std::runtime_error( "公共步骤与固定配置不符 " + action->signature_str );
      if ( action->type == ACTION_VARIABLE || action->type == ACTION_CALL || name == "run_action_list" ||
           wait_step( name ) || name == "retarget" || name == "retarget_auto_attack" )
        continue;
      const auto end = spec.actions.begin() + spec.direct_end();
      const auto found = std::find( spec.actions.begin() + 1, end, name );
      if ( found == end || action->sequence || action->type == ACTION_SEQUENCE || action->sync_action ||
           action->option.target_number || action->option.cycle_players || action->option.wait_on_ready == 1 ||
           ( !action->option.target_str.empty() && action->target != &p ) ||
           action->action_skill != 1 || ( action->target && action->target != &p && !action->target->is_enemy() ) )
        throw std::runtime_error( "技能或施法选项未受支持 " + action->signature_str );
      const auto id = static_cast<unsigned>( found - spec.actions.begin() );
      ids.emplace( action, id );
      prefer( foreground[ id ], action );
      if ( action->trigger_gcd == 0_ms && action->use_off_gcd )
        prefer( off_gcd[ id ], action );
      if ( action->use_while_casting && action->usable_while_casting )
        prefer( while_casting[ id ], action );

      if ( mode == "pure" )
      {
        // 部分职业在延时事件中仍持有条件，例如恶魔猎手的灵魂残片拾取。
        // 解析完成后移除输出条件，保留解析时建立的原生触发和反应跟踪。
        action->if_expr.reset();
        if ( auto* sub = replacement( *action ) )
          sub->if_expr.reset();
      }

      // 不允许原 APL 在策略选择之外自行重新引导或提前取消。保持自然引导和原生中断事件。
      if ( mode == "pure" && ( action->option.chain || action->option.interrupt || action->interrupt_if_expr ||
                               action->early_chain_if_expr || action->cancel_if_expr ) )
      {
        action->option.chain = action->option.interrupt = false;
        action->interrupt_if_expr.reset();
        action->early_chain_if_expr.reset();
        action->cancel_if_expr.reset();
        ++channel_options;
      }
    }
    if ( ids.empty() )
      throw std::runtime_error( "配置中没有可控的前台技能" );
    player_buffs.resize( spec.buffs.size() );
  }

  action_t* native( const action_priority_list_t& list, execute_type et, const action_t* context )
  {
    struct guard_t
    {
      bool& inside;
      ~guard_t() { inside = false; }
    } guard{ inside };
    inside = true;
    return p.player_t::select_action( list, et, context );
  }

  // 纯策略只读取清单中通过核验的公共动作、必要变量和到达这些动作的调用条件。
  action_t* utility( const action_priority_list_t& list, execute_type et, mask_t seen )
  {
    if ( list.internal_id_mask & seen )
      throw std::runtime_error( "公共步骤出现递归调用" );
    seen |= list.internal_id_mask;
    const auto& candidates = et == execute_type::OFF_GCD ? list.off_gcd_actions :
                             et == execute_type::CAST_WHILE_CASTING ? list.cast_while_casting_actions :
                             list.foreground_action_list;
    for ( auto* action : candidates )
    {
      const auto found = projected.find( action );
      if ( found == projected.end() || action->background || !action->action_ready() )
        continue;
      if ( found->second == op_t::fixed )
        return action;
      if ( found->second == op_t::variable )
      {
        if ( action->type != ACTION_VARIABLE )
          throw std::runtime_error( "公共步骤中的变量类型错误" );
        action->execute();
        continue;
      }
      if ( action->type == ACTION_CALL )
      {
        const auto* call = static_cast<call_action_list_t*>( action );
        if ( auto* selected = utility( *call->alist, et, seen ) )
        {
          if ( selected->action_list )
            selected->action_list->used = true;
          return selected;
        }
      }
      else if ( action->name_str == "run_action_list" )
        return utility( *static_cast<run_action_list_t*>( action )->alist, et, seen );
      else
        throw std::runtime_error( "不支持的公共步骤调用" );
    }
    return nullptr;
  }

  const choices_t& available( execute_type et ) const
  {
    return et == execute_type::OFF_GCD ? off_gcd :
           et == execute_type::CAST_WHILE_CASTING ? while_casting : foreground;
  }

  // 临时屏蔽战术条件和目标排序，保留专精覆盖的虚函数 action_ready()。
  // 退出时归还全部表达式和目标。没有调用 APL 来决定技能或技能的目标。
  struct probe_t
  {
    action_t& action;
    std::unique_ptr<expr_t> condition;
    action_t::target_if_mode_e target_mode;
    int cycle;
    player_t* saved;
    bool cast_value, restore_cast;
    explicit probe_t( action_t& a, bool restore = true ) :
      action( a ), condition( std::move( a.if_expr ) ), target_mode( a.target_if_mode ),
      cycle( a.option.cycle_targets ), saved( a.target ),
      cast_value( a.usable_while_casting ), restore_cast( restore )
    {
      action.target_if_mode = action_t::TARGET_IF_NONE;
      action.option.cycle_targets = 0;
      if ( saved && saved->is_enemy() && saved != a.player->target )
        action.set_target( a.player->target );
    }
    ~probe_t()
    {
      action.if_expr = std::move( condition );
      action.target_if_mode = target_mode;
      action.option.cycle_targets = cycle;
      if ( restore_cast )
        action.usable_while_casting = cast_value;
      if ( saved != action.target )
        action.set_target( saved );
    }
  };

  bool can_submit( action_t* a, execute_type et ) const
  {
    if ( !a || a->background )
      return false;
    if ( et != execute_type::FOREGROUND && p.queueing && p.queueing->internal_id == a->internal_id )
      return false;
    if ( et == execute_type::OFF_GCD && ( a->trigger_gcd != 0_ms || !a->usable_during_current_gcd() ) )
      return false;
    const bool restore = mode == "teacher";
    probe_t scoped( *a, restore );
    std::optional<probe_t> sub;
    if ( auto* child = replacement( *a ) )
      sub.emplace( *child, restore );
    // 踏风的 ready() 会按当前引导动态更新 usable_while_casting。
    // 与 special_execute_event_t 一样，先检查技能，再决定本次轮询能否提交。
    return a->cost_affordable() && a->action_ready() &&
           ( et != execute_type::CAST_WHILE_CASTING || a->usable_during_current_cast() );
  }

  bool attackable( player_t* enemy ) const
  {
    if ( !enemy || !enemy->is_enemy() || enemy->is_sleeping() ||
         ( enemy->debuffs.invulnerable && enemy->debuffs.invulnerable->check() ) ||
         !retarget->target_ready( enemy ) )
      return false;
    for ( unsigned i = 1; i < spec.direct_end(); ++i )
    {
      const auto* a = foreground[ i ];
      if ( !a || a->background || !a->harmful || !a->target || !a->target->is_enemy() )
        continue;
      if ( !p.sim->distance_targeting_enabled || a->range <= 0 ||
           p.get_player_distance( *enemy ) <= a->range + enemy->combat_reach )
        return true;
    }
    return false;
  }

  mask_t legal_mask( execute_type et ) const
  {
    mask_t mask = bit( 0 );
    const auto& choices = available( et );
    for ( unsigned i = 1; i < spec.direct_end(); ++i )
      if ( can_submit( choices[ i ], et ) )
        mask |= bit( i );
    const auto& targets = p.sim->target_non_sleeping_list;
    if ( et == execute_type::FOREGROUND && targets.size() > 1 && !p.queueing && !p.executing && !p.channeling &&
         p.gcd_ready <= p.sim->current_time() && p.gcd_ready > last_target &&
         p.prev_gcd_actions.size() != last_target_gcd && retarget->ready() &&
         retarget->has_movement_directionality() && retarget->line_cooldown->up() )
    {
      for ( unsigned i = 0; i < spec.slots && i < targets.size(); ++i )
        if ( targets[ i ] != p.target && attackable( targets[ i ] ) )
          mask |= bit( spec.direct_end() + i );
    }
    return mask;
  }

  int target_slot( const player_t* target ) const
  {
    const auto& targets = p.sim->target_non_sleeping_list;
    for ( unsigned i = 0; i < spec.slots && i < targets.size(); ++i )
      if ( target == targets[ i ] )
        return static_cast<int>( i + 1 );
    return 0;
  }

  int teacher_id( action_t* a, mask_t mask, execute_type et )
  {
    if ( !a )
      return 0;
    if ( wait_step( keyword( *a ) ) )
    {
      ++counts.pooling;
      return 0;
    }
    const int slot = target_slot( a->target );
    if ( a->target && a->target->is_enemy() && a->target != p.target )
      ++counts.secondary;
    int label = id_for( a );
    if ( a->name_str == "retarget" && slot )
      label = static_cast<int>( spec.direct_end() ) + slot - 1;
    if ( label >= 0 && mask & bit( label ) )
      return label;
    if ( et != execute_type::FOREGROUND &&
         ( ( p.queueing && p.queueing->internal_id == a->internal_id ) ||
           ( et == execute_type::OFF_GCD && !a->usable_during_current_gcd() ) ||
           ( et == execute_type::CAST_WHILE_CASTING && !a->usable_during_current_cast() ) ) )
    {
      ++counts.blocked_poll;
      return 0;
    }
    // 轮回之触可能只满足某一副目标的生命阈值。主目标无权执行该动作，
    // 因此保留原生事件并单列审计，不能放宽掩码或标成主目标上的训练动作。
    if ( p.specialization() == MONK_WINDWALKER && keyword( *a ) == "touch_of_death" && label > 0 &&
         slot && p.target && a->target != p.target && a->target->is_enemy() &&
         !a->target_ready( p.target ) && a->target_ready( a->target ) )
      return -1;
    throw std::runtime_error(
      "原生示范动作不在可控掩码中 " + a->signature_str + " t=" +
      std::to_string( p.sim->current_time().total_seconds() ) + " event=" + std::to_string( static_cast<int>( et ) ) +
      " primary=" + std::to_string( target_slot( p.target ) ) + " actual=" + std::to_string( slot ) +
      " id=" + std::to_string( label ) + " mask=" + std::to_string( mask ) );
  }

  action_t* resolve( unsigned id, execute_type et )
  {
    if ( !id )
      return nullptr;
    action_t* selected = nullptr;
    if ( id >= spec.direct_end() )
    {
      auto* target = p.sim->target_non_sleeping_list.at( id - spec.direct_end() );
      retarget->set_target( target );
      selected = retarget;
      last_target = p.sim->current_time();
      last_target_gcd = p.prev_gcd_actions.size();
    }
    else
    {
      selected = available( et )[ id ];
      if ( !selected )
        throw std::runtime_error( "动作在当前事件中不可用" );
      if ( selected->target && selected->target->is_enemy() && selected->target != p.target )
        selected->set_target( p.target );
    }
    if ( selected->action_list )
      selected->action_list->used = true;
    return selected;
  }
