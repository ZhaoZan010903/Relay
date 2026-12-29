      // 第四版只保留初始化后真实激活的英雄树和每项天赋的实际等级。
      // 不接触天赋导出串、场景名、装备编号、示范选择或随机状态。
      talents.reserve( spec.hero_trees.size() + spec.trait_ids.size() );
      for ( auto tree : spec.hero_trees )
        talents.push_back( p.player_sub_trees.count( tree ) ? 1.0f : 0.0f );
      for ( auto entry : spec.trait_ids )
      {
        const auto it = std::find_if( p.player_traits.begin(), p.player_traits.end(), [ entry ]( const auto& trait ) {
          return std::get<1>( trait ) == entry;
        } );
        talents.push_back( it == p.player_traits.end() ? 0.0f : static_cast<float>( std::get<2>( *it ) ) );
      }
