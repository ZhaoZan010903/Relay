    if ( p.specialization() == HUNTER_BEAST_MASTERY )
    {
      // 与原版 howl_summon.ready 及三个分项的语义相同。只读取当前已生效状态。
      const auto& [ bear, wyvern, boar, nature, hog, cry, incoming ] = beast_buffs;
      const auto stacks = []( const buff_t* b ) { return b ? b->check() : 0; };
      add( stacks( bear ) || stacks( wyvern ) || stacks( boar ) );
      add( stacks( bear ) );
      add( stacks( wyvern ) );
      add( stacks( boar ) );
      add( nature ? nature->stack_react() : 0 );
      add( stacks( hog ) );
      add( stacks( hog ) ? seconds( hog->remains() ) : 0 );
      add( stacks( cry ) > 0 );
      add( stacks( cry ) ? seconds( cry->remains() ) : 0 );
      add( stacks( incoming ) > 0 );
    }
