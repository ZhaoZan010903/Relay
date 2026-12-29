      if ( p.specialization() == HUNTER_BEAST_MASTERY )
      {
        // 仅缓存角色已有的公开增益，不建立表达式，也不启用额外反应时间采样。
        constexpr std::array names{
          "howl_of_the_pack_leader_bear", "howl_of_the_pack_leader_wyvern",
          "howl_of_the_pack_leader_boar", "natures_ally", "hogstrider",
          "wyverns_cry", "stampede_incoming"
        };
        for ( unsigned j = 0; j < names.size(); ++j )
          beast_buffs[ j ] = buff_t::find( &p, names[ j ] );
      }
