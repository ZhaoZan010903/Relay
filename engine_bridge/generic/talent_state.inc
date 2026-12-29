    for ( float value : talents )
      add( value );
    // 野性德鲁伊的月之灵保留独立的持续伤害名。较长的月火效果也可能阻止其覆盖。
    if ( p.specialization() == DRUID_FERAL )
    {
      for ( unsigned i = 0; i < spec.slots; ++i )
      {
        const auto* enemy = i < targets.size() ? targets[ i ] : nullptr;
        for ( const auto* name : { "lunar_inspiration", "moonfire" } )
        {
          const auto* effect = enemy ? enemy->find_dot( name, &p ) : nullptr;
          add( effect ? effect->current_stack() : 0 );
          add( effect && effect->is_ticking() ? seconds( effect->remains() ) : 0 );
        }
      }
    }
