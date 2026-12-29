    // 蓄力档位是玩家在释放前可以选择的参数。按固定配置中的显式请求分别编码，
    // 实际释放时长、天赋上限、瞬发与打断仍完全由原职业模块决定。
    const auto key = line.substr( 0, line.find( ',' ) );
    if ( a.player->specialization() != EVOKER_DEVASTATION || ( key != "eternity_surge" && key != "fire_breath" ) )
      return key;
    constexpr std::string_view tag = ",empower_to=";
    const auto start = line.find( tag );
    if ( start == std::string_view::npos || line.find( tag, start + 1 ) != std::string_view::npos )
      throw std::runtime_error( "蓄力技能缺少唯一档位" );
    const auto value = line.substr( start + tag.size() );
    if ( value.empty() || value.front() < '1' || value.front() > '4' || ( value.size() > 1 && value[ 1 ] != ',' ) )
      throw std::runtime_error( "蓄力技能的请求档位非法" );
    const auto rank = static_cast<unsigned>( value.front() - '1' );
    static constexpr std::array<std::string_view, 4> surge{
      "eternity_surge_rank_1", "eternity_surge_rank_2", "eternity_surge_rank_3", "eternity_surge_rank_4"
    };
    static constexpr std::array<std::string_view, 4> breath{
      "fire_breath_rank_1", "fire_breath_rank_2", "fire_breath_rank_3", "fire_breath_rank_4"
    };
    return key == "eternity_surge" ? surge[ rank ] : breath[ rank ];
