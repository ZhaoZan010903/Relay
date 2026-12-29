"""Add a separate 5-player paired battle instrument to a *team-only* build.

The release used for the 24 canonical single-player profiles is kept separate.
The generic bridge independently validates the membership and ally order. Both
baseline and actor use the exact same reset operation. The scalar written to
RELAY_PAIR_LOG is sim_t::iteration_dmg / elapsed, i.e. the entire raid DPS.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from . import streams
from .scenarios import require

TEAM_RESET=streams.RESET.replace('player_no_pet_list.size() != 1','player_no_pet_list.size() != 5').replace(
    'one player and one thread.','a fixed five-player team and one thread.').replace(
        'independent, paired iterations.','five-player paired iterations.')


def transform(text, team=True):
    if TEAM_RESET in text:
        text=streams.replace_once(text,TEAM_RESET,streams.RESET)
    if streams.RESET in text:
        text=streams.replace_once(text,streams.HEADERS,'#include <algorithm>')
        text=streams.replace_once(text,streams.RESET,'  if ( deterministic )\n    seed = rng().reseed();')
        text=streams.replace_once(text,streams.RECORD,'  total_dmg.add( iteration_dmg );')
    require(hashlib.sha256(text.encode()).hexdigest()==streams.UPSTREAM,'unexpected SimC evaluation source')
    stock=streams.patch(text)
    return streams.replace_once(stock,streams.RESET,TEAM_RESET) if team else stock


def apply(source,team,check):
    file=Path(source)/streams.NAME
    previous=file.read_text(encoding='utf-8')
    current=transform(previous,team=team)
    if check:
        require(previous==current,'instrumentation mismatch')
    elif current!=previous:
        file.write_text(current,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--restore-single',action='store_true')
    a=p.parse_args()
    apply(a.source,not a.restore_single,a.check)
