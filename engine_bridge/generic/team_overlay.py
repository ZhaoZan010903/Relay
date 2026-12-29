"""为独立的五人增辉试验生成 C++ 入口，单人程序不包含下列替换。"""

from pathlib import Path

HERE = Path(__file__).resolve().parent


def snippet(name):
    return (HERE / "team" / name).read_text(encoding="utf8").rstrip()


def render(name, transform, version="v3"):
    source = (HERE / name).read_text(encoding="utf8")
    if name == "agent.inc":
        edits = (
            (
                "static void prepare_targets(",
                snippet("roster.inc") + "\n\nstatic void prepare_targets(",
            ),
            (
                '  if ( p.find_action_priority_list( "zz_generic_target" ) )',
                '  if ( !is_controller( p ) )\n    return;\n  if ( p.find_action_priority_list( "zz_generic_target" ) )',
            ),
            ("p.sim->player_no_pet_list.size() != 1", "!is_controller( p )"),
            (
                "通用决策桥仅支持单玩家、单线程和固定迭代数",
                "增辉团队实验仅支持固定五人、单线程和固定迭代数",
            ),
            (
                "  if ( current )\n",
                "  if ( !is_controller( p ) )\n    return;\n  if ( current )\n",
            ),
            ("      bind();", "      bind();\n      bind_team();"),
            (
                "if ( action->name_str == spec.actions[ i ] )",
                "if ( action->name_str == spec.actions[ i ] || id_for( action ) == static_cast<int>( i ) )",
            ),
        )
    elif name == "io.inc":
        edits = (
            (
                r"\tprimary_slot\taction_slot\n",
                r"\tprimary_slot\taction_slot\tally_slot\n",
            ),
            (
                "    field( action ? target_slot( action->target ) : 0 );",
                "    field( action ? target_slot( action->target ) : 0 );\n    field( action ? ally_slot( action->target ) : 0 );",
            ),
            (
                "range::accumulate( p.pet_list, p.iteration_dmg, &player_t::iteration_dmg )",
                "range::accumulate( p.sim->target_list, 0.0, &player_t::iteration_dmg_taken )",
            ),
        )
    elif name == "control.inc":
        keyword = (HERE / "extra.inc").read_text(encoding="utf8").rstrip()
        keyword = keyword.replace("EVOKER_DEVASTATION", "EVOKER_AUGMENTATION")
        edits = (
            ("    return line.substr( 0, line.find( ',' ) );", keyword),
            (
                "  int id_for( const action_t* action ) const",
                snippet("control.inc")
                + "\n\n  int id_for( const action_t* action ) const",
            ),
            (
                "    const auto found = ids.find( action );",
                '    const auto found = ids.find( action );\n    if ( found != ids.end() && action->name_str == "prescience" )\n      return prescience_id( action->target );',
            ),
            (
                "      const auto name = keyword( *action );",
                '      const auto skill = keyword( *action );\n      const auto name = skill == "prescience" ? prescience[ 0 ] : skill;\n      if ( skill == "prescience" && action->signature_str.find( "use_auto" ) != std::string::npos )\n        throw std::runtime_error( "先知先觉禁止自动选人" );',
            ),
            (
                "        action->if_expr.reset();",
                '        action->if_expr.reset();\n        if ( skill == "prescience" )\n        {\n          action->target_if_mode = action_t::TARGET_IF_NONE;\n          action->target_if_expr.reset();\n        }',
            ),
            (
                "bool can_submit( action_t* a, execute_type et ) const",
                "bool can_submit( action_t* a, execute_type et, unsigned id ) const",
            ),
            (
                "    probe_t scoped( *a, restore );",
                "    probe_t scoped( *a, restore );\n    if ( auto* ally = ally_for( id ) )\n      a->set_target( ally );",
            ),
            (
                "if ( can_submit( choices[ i ], et ) )",
                "if ( can_submit( choices[ i ], et, i ) )",
            ),
            (
                "      if ( selected->target && selected->target->is_enemy() && selected->target != p.target )",
                "      if ( auto* ally = ally_for( id ) )\n        selected->set_target( ally );\n      else if ( selected->target && selected->target->is_enemy() && selected->target != p.target )",
            ),
        )
    elif name == "state.inc":
        edits = (
            (
                "    if ( pos != spec.width )",
                snippet("state.inc") + "\n    if ( pos != spec.width )",
            ),
        )
    else:
        raise ValueError("未知的团队桥接文件")
    body = transform(source, edits=edits)
    if version == "v3.1" and name == "control.inc":
        anchor = "      const auto skill = keyword( *action );"
        value = (
            anchor
            + """
      if ( skill == "cancel_buff" && !std::string_view( action->signature_str ).starts_with( "cancel_buff,name=tip_the_scales," ) )
        throw std::runtime_error( "增辉仅允许取消 tip_the_scales" );"""
        )
        body = transform(body, edits=((anchor, value),))
    return body.encode()
