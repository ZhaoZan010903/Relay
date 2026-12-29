    // 与固定版 sc_rogue.cpp 里的 rtb_buffs 表达式相同。只读取当前已生效的点数。
    if ( p.specialization() == ROGUE_OUTLAW )
    {
      const auto* container = buff_t::find( &p, "roll_the_bones" );
      add( container ? container->check_value() : 0.0 );
    }
