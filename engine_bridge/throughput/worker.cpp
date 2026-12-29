// SPDX-License-Identifier: LicenseRef-Relay-Personal-NC-1.0
// Common read-only DBC initialization. One child per independent invocation,
// including its full warm-up and all the original batch's iterations.
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace
{
namespace fs = std::filesystem;

void check( bool condition )
{
  if ( !condition ) throw std::invalid_argument( "invalid G0 batch job" );
}

template<class T>
T number( const std::string& input )
{
  T value{};
  const char* end = input.data() + input.size();
  auto parsed = std::from_chars( input.data(), end, value );
  check( parsed.ec == std::errc{} && parsed.ptr == end );
  return value;
}

void option( const char* key, const std::string& value )
{
  if ( setenv( key, value.c_str(), 1 ) != 0 ) _exit( 73 );
}

std::int64_t micros( timeval value )
{
  return value.tv_sec * 1000000LL + value.tv_usec;
}

struct job_t
{
  std::string out, mode, policy, seed, temperature, policy_seed, record;
  std::vector<std::string> args;

  explicit job_t( const std::string& line )
  {
    check( line.size() <= 16384 && line.find( '\r' ) == std::string::npos &&
           line.find( '\0' ) == std::string::npos );
    std::vector<std::string> fields;
    std::size_t start = 0;
    for ( ;; )
    {
      const auto next = line.find( '\t', start );
      fields.push_back( line.substr( start, next - start ) );
      if ( next == std::string::npos ) break;
      start = next + 1;
    }
    check( fields.size() == 12 );
    out = fields[ 0 ];
    const auto& profile = fields[ 1 ];
    mode = fields[ 2 ];
    policy = fields[ 3 ];
    const auto& targets = fields[ 4 ];
    const auto& seconds = fields[ 5 ];
    const auto count = number<unsigned>( fields[ 6 ] );
    seed = fields[ 7 ];
    const auto& talents = fields[ 8 ];
    temperature = fields[ 9 ];
    policy_seed = fields[ 10 ];
    record = fields[ 11 ];
    const auto base = number<std::uint64_t>( seed );
    const float temp = number<float>( temperature );
    check( fs::path( out ).is_absolute() && fs::path( profile ).is_absolute() &&
           fs::path( profile ).filename() == "G0.simc" && fs::is_regular_file( profile ) );
    check( mode == "observe" || mode == "off" || mode == "pure" || mode == "teacher" );
    check( mode == "pure" ? ( fs::path( policy ).is_absolute() && fs::is_regular_file( policy ) )
                          : policy == "-" && temp == 0 );
    check( std::isfinite( temp ) && temp >= 0 && number<std::uint64_t>( policy_seed ) > 0 );
    check( targets == "1" || targets == "2" || targets == "3" || targets == "5" || targets == "8" );
    check( seconds == "90" || seconds == "180" || seconds == "300" );
    check( count > 0 && count <= 4096 && base >= 4000000 && base < ( 1ULL << 44 ) - count );
    check( record == "scores" || record == "summary" || record == "full" || record == "trace" );
    args.push_back( profile );
    if ( talents != "-" )
    {
      check( !talents.empty() && talents.size() < 2048 &&
             talents.find_first_not_of( "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=" )
               == std::string::npos );
      args.push_back( "talents=" + talents );
    }
    args.insert( args.end(), { "threads=1", "target_error=0", "fixed_time=1", "vary_combat_length=0",
                              "fight_style=Patchwerk", "deterministic=0", "report_details=1",
                              "desired_targets=" + targets, "max_time=" + seconds,
                              "seed=" + seed, "iterations=" + std::to_string( count + 1 ) } );
    if ( record == "full" || record == "trace" )
      args.push_back( "json=run.json,version=2,full_states=1" );
  }

  void enter() const
  {
    if ( ::mkdir( out.c_str(), 0700 ) || ::chdir( out.c_str() ) ) _exit( 74 );
    int log = ::open( "stderr.log", O_WRONLY | O_CREAT | O_EXCL, 0600 );
    int null = ::open( "/dev/null", O_RDWR );
    if ( log < 0 || null < 0 || dup2( log, STDERR_FILENO ) < 0 ||
         dup2( null, STDOUT_FILENO ) < 0 || dup2( null, STDIN_FILENO ) < 0 ) _exit( 75 );
    ::close( log );
    ::close( null );
    if ( unsetenv( "RELAY_BATCH_STDIN" ) != 0 ) _exit( 76 );
    option( "RELAY_PAIR_LOG", "paired.tsv" );
    option( "RELAY_PAIR_BASE", seed );
    if ( mode == "off" ) return;
    option( "RELAY_MODE", mode );
    if ( record != "scores" ) option( "RELAY_SUMMARY", "summary.tsv" );
    if ( mode == "pure" )
    {
      option( "RELAY_POLICY", policy );
      option( "RELAY_TEMPERATURE", temperature );
      option( "RELAY_SEED", policy_seed );
    }
    if ( record == "trace" && mode != "observe" )
    {
      option( "RELAY_TRACE", "trace.tsv" );
      option( "RELAY_GENERIC_EVENTS", "events.tsv" );
      option( "RELAY_GENERIC_CATALOG", "catalog.tsv" );
    }
  }
};
} // namespace

int relay_batch( std::vector<std::string>& child_args )
{
  for ( char** p = environ; *p; ++p )
  {
    const std::string_view key( *p );
    check( !key.starts_with( "RELAY_" ) || key == "RELAY_BATCH_STDIN=1" );
  }
  check( std::distance( fs::directory_iterator( "/proc/self/task" ), fs::directory_iterator() ) == 1 );
  const pid_t parent = ::getpid();
  std::cout << "READY\n" << std::flush;
  std::string line;
  while ( std::getline( std::cin, line ) )
  {
    const job_t job( line );
    const pid_t child = ::fork();
    if ( child < 0 ) return 71;
    if ( !child )
    {
      if ( ::prctl( PR_SET_PDEATHSIG, SIGTERM ) != 0 || ::getppid() != parent ) ::_exit( 72 );
      job.enter();
      child_args = job.args;
      return -1;  // Continue inside untouched SimC option parsing and simulation.
    }
    int status = 0;
    rusage used{};
    pid_t done;
    do { done = ::wait4( child, &status, 0, &used ); } while ( done < 0 && errno == EINTR );
    if ( done != child ) return 77;
    const int rc = WIFEXITED( status ) ? WEXITSTATUS( status ) : 128 + WTERMSIG( status );
    std::cout << rc << '\t' << micros( used.ru_utime ) << '\t' << micros( used.ru_stime )
              << '\t' << used.ru_maxrss << '\n' << std::flush;
    if ( rc || !std::cout ) return 78;
  }
  return std::cin.eof() ? 0 : 79;
}
