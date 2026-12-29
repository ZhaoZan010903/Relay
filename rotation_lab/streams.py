#!/usr/bin/env python3
"""Install the opt-in, single-thread evaluation instrumentation into the pinned SimC checkout."""
from pathlib import Path
import argparse
import hashlib
import difflib

UPSTREAM = 'f87fa5298712fa7b935422cd98425a5afdddf1a265fc0a80392c788bb3d0e799'
NAME = 'engine/sim/sim.cpp'
HEADERS = '''#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>'''
RESET = '''  // RELAY_PAIR_BASE: independent, paired iterations. Disabled in stock runs.
  if ( const char* begin = std::getenv( "RELAY_PAIR_BASE" ); begin && current_iteration >= 0 )
  {
    uint64_t base = 0;
    const char* end = begin + std::char_traits<char>::length( begin );
    auto parsed = std::from_chars( begin, end, base );
    if ( parsed.ec != std::errc{} || parsed.ptr != end || base == 0 ||
         base > UINT64_MAX - static_cast<uint64_t>( iterations ) ||
         threads != 1 || target_error != 0 || deterministic || single_actor_batch ||
         player_no_pet_list.size() != 1 )
      throw std::runtime_error( "Invalid paired run. Require fixed iteration count, one player and one thread." );
    seed = base + static_cast<uint64_t>( current_iteration );
    rng().seed( seed );
    rng().reset();
  }
  else if ( deterministic )
    seed = rng().reseed();'''
RECORD = r'''  total_dmg.add( iteration_dmg );
  // Same sample membership as the engine: iteration zero is warmup only in repeated runs.
  if ( const char* path = std::getenv( "RELAY_PAIR_LOG" ); path && ( iterations == 1 || current_iteration > 0 ) )
  {
    if ( !std::getenv( "RELAY_PAIR_BASE" ) )
      throw std::runtime_error( "RELAY_PAIR_LOG requires explicit iteration seeds." );
    static std::ofstream out( path, std::ios::out | std::ios::trunc );
    const double elapsed = current_time().total_seconds();
    if ( !out || elapsed <= 0 || !std::isfinite( iteration_dmg ) )
      throw std::runtime_error( "Cannot record paired combat result." );
    out << current_iteration << '\t' << seed << '\t' << std::setprecision( 17 ) << elapsed
        << '\t' << iteration_dmg << '\t' << iteration_dmg / elapsed << '\n';
    out.flush();
    if ( !out )
      throw std::runtime_error( "Paired combat result could not be written." );
  }'''

def replace_once(text, old, new):
    if text.count(old)!=1:
        raise RuntimeError(f'Expected unique match for {old[:35]}')
    return text.replace(old,new)

def patch(text):
    text=replace_once(text,'#include <algorithm>',HEADERS)
    text=replace_once(text,'  if ( deterministic )\n    seed = rng().reseed();',RESET)
    return replace_once(text,'  total_dmg.add( iteration_dmg );',RECORD)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--diff',action='store_true')
    parser.add_argument('--remove',action='store_true')
    args=parser.parse_args()
    target=args.source/NAME
    original=target.read_text(encoding='utf-8')
    if '// RELAY_PAIR_BASE:' in original:
        original=replace_once(original,HEADERS,'#include <algorithm>')
        original=replace_once(original,RESET,'  if ( deterministic )\n    seed = rng().reseed();')
        original=replace_once(original,RECORD,'  total_dmg.add( iteration_dmg );')
    if hashlib.sha256(original.encode()).hexdigest()!=UPSTREAM:
        raise RuntimeError('Expected SimC 852a466, refusing to modify a different revision')
    edited=original if args.remove else patch(original)
    if args.diff:
        print(''.join(difflib.unified_diff(original.splitlines(True),edited.splitlines(True),'a/'+NAME,'b/'+NAME)),end='')
    elif target.read_text()!=edited:
        target.write_text(edited,encoding='utf-8')

if __name__=='__main__':
    main()
