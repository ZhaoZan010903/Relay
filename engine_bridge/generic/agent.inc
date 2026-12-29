// 仅编入 player.cpp。状态由单线程的一个玩家持有，宠物、敌人和其他调用不进入桥接。
#include "policy.hpp"
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string_view>
#include <unordered_map>
#include "schema.hpp"

namespace relay_generic
{
// buff.cpp 仅在下列作用域中跳过由额外状态探测引起的受益次数累计。
// 实际战斗动作和示范选择均在此作用域之外，增益层数和数值照常返回。
extern thread_local bool observing;
struct observation_t
{
  bool saved = observing;
  player_stat_cache_t& cache;
  // 只保留已有的有效标记。未初始化的属性值不能复制或解释。
  decltype( cache.valid ) valid;
  decltype( cache.spell_power_valid ) spell, damage, healing;
  decltype( cache.weapon_attack_power_valid ) weapon;
  decltype( cache.pet_damage_multiplier_valid ) pets;
  explicit observation_t( player_t& actor ) :
    cache( actor.cache ), valid( cache.valid ), spell( cache.spell_power_valid ),
    damage( cache.player_mult_valid ), healing( cache.player_heal_mult_valid ),
    weapon( cache.weapon_attack_power_valid ), pets( cache.pet_damage_multiplier_valid )
  {
    observing = true;
  }
  ~observation_t()
  {
    // 额外观测可能提前填充急速或暴击等缓存。让实际战斗在原生时机首次查询。
    cache.valid = valid;
    cache.spell_power_valid = spell;
    cache.player_mult_valid = damage;
    cache.player_heal_mult_valid = healing;
    cache.weapon_attack_power_valid = weapon;
    cache.pet_damage_multiplier_valid = pets;
    observing = saved;
  }
};

using mask_t = std::uint64_t;
constexpr mask_t bit( unsigned i ) { return mask_t{ 1 } << i; }

static std::string env( const char* key )
{
  const auto* s = std::getenv( key );
  return s ? s : "";
}

template <typename T>
static T number( const char* key, T fallback )
{
  const auto s = env( key );
  if ( s.empty() )
    return fallback;
  T value{};
  const auto* end = s.data() + s.size();
  const auto result = std::from_chars( s.data(), end, value );
  if ( result.ec != std::errc{} || result.ptr != end )
    throw std::runtime_error( std::string( "无效数值参数 " ) + key );
  return value;
}

static void prepare_targets( player_t& p )
{
  if ( !p.is_player() )
    return;
  const auto mode = env( "RELAY_MODE" );
  if ( mode != "teacher" && mode != "pure" )
    return;
  if ( p.find_action_priority_list( "zz_generic_target" ) )
    throw std::runtime_error( "zz_generic_target 已被配置占用" );
  p.get_action_priority_list( "zz_generic_target" )->add_action( "retarget" );
}

struct agent_t
{
  player_t& p;
  const spec_t& spec;
  const std::string mode;
  bool inside = false;
  bool evaluating = false;
  bool collecting = false;
  bool started = false;
  std::ofstream trace, summary, events, catalog;
  std::string row;
  std::mt19937_64 policy_rng;
  combat_ai::Policy policy;
  std::uint64_t policy_seed = 1;
  float temperature = 0;
  std::array<float, 512> x{};
  using choices_t = std::array<action_t*, 64>;
  choices_t foreground{}, off_gcd{}, while_casting{};
  // 对应 APL 的 action.<技能>.in_flight_count，同名技能的多个实例一起计数。
  std::array<std::vector<const action_t*>, 64> projectiles;
  std::unordered_map<const action_t*, unsigned> ids;
  std::unordered_map<const action_t*, op_t> projected;
  std::vector<const buff_t*> player_buffs;
  action_t* retarget = nullptr;
  timespan_t last_target = timespan_t::min();
  std::size_t last_target_gcd = std::numeric_limits<std::size_t>::max();
  unsigned channel_options = 0;

  struct counters_t
  {
    unsigned decisions = 0, forced = 0, fixed = 0, routed = 0, pooling = 0;
    unsigned queries = 0, delegated = 0, fallback = 0, secondary = 0, blocked_poll = 0;
    unsigned target_routes = 0, secondary_only = 0;
    std::array<unsigned, 3> opportunities{};
    std::array<unsigned, 64> selected{};
  } counts;

#include "io.inc"
#include "control.inc"
#include "state.inc"

  agent_t( player_t& actor, std::string input_mode ) :
    p( actor ), spec( spec_for( actor.specialization() ) ), mode( std::move( input_mode ) )
  {
    if ( p.sim->threads != 1 || p.sim->player_no_pet_list.size() != 1 || p.sim->single_actor_batch ||
         p.sim->target_error != 0 || p.sim->iterations <= 0 )
      throw std::runtime_error( "通用决策桥仅支持单玩家、单线程和固定迭代数" );
    if ( mode != "pure" && mode != "teacher" && mode != "observe" )
      throw std::runtime_error( "通用决策桥仅支持 off、observe、teacher 和 pure" );
    if ( std::getenv( "RELAY_BRANCH_FILE" ) || number( "RELAY_DAGGER", 0u ) != 0 )
      throw std::runtime_error( "通用版未开放单步干预或同步示范标注" );
    if ( number( "RELAY_SCHEMA_ID", spec.schema_id ) != spec.schema_id || spec.width > x.size() ||
         spec.actions.size() > 64 || !spec.slots || spec.slots > 8 || spec.actions.front() != "wait" )
      throw std::runtime_error( "通用版专精清单不匹配" );
    if ( mode == "pure" )
    {
      std::string error;
      if ( !policy.load( env( "RELAY_POLICY" ), error ) )
        throw std::runtime_error( "纯策略模型加载失败 " + error );
      if ( policy.mixed() || policy.schema_id() != spec.schema_id ||
           policy.num_features() != static_cast<int>( spec.width ) ||
           policy.num_actions() != static_cast<int>( spec.actions.size() ) )
        throw std::runtime_error( "纯策略模型和专精清单不匹配" );
      temperature = number( "RELAY_TEMPERATURE", 0.0f );
      if ( !std::isfinite( temperature ) || temperature < 0 )
        throw std::runtime_error( "采样温度必须是非负有限数" );
      policy_seed = number( "RELAY_SEED", std::uint64_t{ 1 } );
    }
    else if ( !env( "RELAY_POLICY" ).empty() )
      throw std::runtime_error( "示范和观察模式不能加载模型" );
    if ( mode != "observe" )
    {
      bind();
      for ( unsigned i = 1; i < spec.direct_end(); ++i )
        for ( const auto* action : p.action_list )
          if ( action->name_str == spec.actions[ i ] )
            projectiles[ i ].push_back( action );
    }
    open_logs();
  }

  void begin()
  {
    counts = {};
    started = true;
    collecting = p.sim->iterations == 1 || p.sim->current_iteration > 0;
    last_target = timespan_t::min();
    last_target_gcd = std::numeric_limits<std::size_t>::max();
    if ( temperature > 0 )
      policy_rng.seed( policy_seed + static_cast<std::uint64_t>( p.sim->current_iteration ) );
  }

  action_t* select( const action_priority_list_t& list, execute_type et, const action_t* context )
  {
    if ( mode == "observe" || !started )
      return native( list, et, context );
    if ( evaluating )
      throw std::runtime_error( "技能或公共步骤在可用性检查期间递归请求输出决策" );
    struct eval_guard_t
    {
      bool& active;
      ~eval_guard_t() { active = false; }
    } guard{ evaluating };
    evaluating = true;
    if ( context )
    {
      ++counts.queries;
      if ( mode == "pure" )
        throw std::runtime_error( "纯策略不支持通过原 APL 重新判断引导打断" );
      return native( list, et, context );
    }
    if ( p.current.skill != 1 || p.current.skill_debuff != 0 || p.strict_sequence || list.random )
      throw std::runtime_error( "不支持随机失误、随机列表或强制动作序列" );
    if ( mode == "pure" )
    {
      if ( &list != p.default_action_list )
        throw std::runtime_error( "纯策略不能切换根动作列表" );
      if ( auto* fixed = utility( list, et, 0 ) )
      {
        ++counts.fixed;
        audit( "fixed", et, fixed, -1 );
        return fixed;
      }
    }

    // 先计算观测和合法性。示范动作及其目标在完成观测后才可见，仅写入标签或审计文件。
    mask_t mask;
    {
      observation_t scope( p );
      mask = legal_mask( et );
      observe( et, mask );
    }
    action_t* result = nullptr;
    float logp = 0;
    int chosen = -1;
    if ( mode == "teacher" )
    {
      result = native( list, et, nullptr );
      if ( result && is_fixed( result ) )
      {
        ++counts.fixed;
        audit( "fixed", et, result, -1 );
        return result;
      }
      if ( result && result->name_str == "run_action_list" )
      {
        ++counts.routed;
        audit( "route", et, result, -1 );
        return result;
      }
      // 原生列表有时会频繁重新指定同一目标，或只调整自动攻击的目标。
      // 这些事件不对应可执行的主目标切换，不可伪装成训练中的等待或输出技能。
      if ( result && ( ( result->name_str == "retarget" && result->target == p.target ) ||
                         result->name_str == "retarget_auto_attack" ) )
      {
        ++counts.target_routes;
        audit( "target_route", et, result, -1 );
        return result;
      }
      chosen = teacher_id( result, mask, et );
      if ( chosen < 0 )
      {
        ++counts.secondary_only;
        audit( "secondary_only", et, result, id_for( result ) );
        return result;
      }
    }
    else
    {
      const double draw = temperature > 0 ? std::generate_canonical<double, 53>( policy_rng ) : 0;
      chosen = policy.choose( std::span<const float>( x.data(), spec.width ), mask, temperature, draw, &logp );
      if ( chosen < 0 || chosen >= static_cast<int>( spec.actions.size() ) ||
           !( mask & bit( chosen ) ) || !std::isfinite( logp ) )
        throw std::runtime_error( "纯策略返回非法动作或概率" );
      result = resolve( static_cast<unsigned>( chosen ), et );
    }
    audit( "step", et, result, chosen );
    ++counts.decisions;
    ++counts.selected[ chosen ];
    ++counts.opportunities[ static_cast<unsigned>( et ) ];
    counts.forced += std::has_single_bit( mask );
    record( mask, chosen, logp );
    return result;
  }
};

static thread_local std::unique_ptr<agent_t> current;

static agent_t* get( const player_t& p )
{
  return current && &current->p == &p ? current.get() : nullptr;
}

static void release( const player_t& p )
{
  if ( get( p ) )
    current.reset();
}

static void attach( player_t& p )
{
  if ( !p.is_player() )
    return;
  const auto mode = env( "RELAY_MODE" );
  if ( mode.empty() || mode == "off" )
  {
    if ( mode.empty() && ( !env( "RELAY_POLICY" ).empty() || !env( "RELAY_TRACE" ).empty() ||
                           !env( "RELAY_SUMMARY" ).empty() || !env( "RELAY_GENERIC_EVENTS" ).empty() ||
                           !env( "RELAY_GENERIC_CATALOG" ).empty() ) )
      throw std::runtime_error( "使用决策桥请显式指定 RELAY_MODE" );
    return;
  }
  if ( current )
    throw std::runtime_error( "同一线程同时存在多个决策角色" );
  current = std::make_unique<agent_t>( p, mode );
}
}
