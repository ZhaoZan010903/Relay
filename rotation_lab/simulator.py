"""Audited SimC invocations. No socket, game-client, API or keyboard input."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from statistics import fmean
import csv
import io
import json
import math
import os
import subprocess
import tempfile
import time
from .scenarios import CONFIG, Scene, digest, require

PLAYER_CONTROLS = ('name','level','role','race','specialization','talents','potion','flask','food','augmentation',
                   'temporary_enchant','world_lag','world_lag_stddev','brain_lag','brain_lag_stddev',
                   'reaction_offset','reaction_max','reaction_mean','reaction_stddev','reaction_nu',
                   'ready_type','gear','bugs','dbc')
def clean_env():
    # Credentials, user environment overrides and ambient bridge options stay out of the process.
    return {'PATH':os.environ.get('PATH','/usr/bin:/bin'),'LANG':'C','LC_ALL':'C','HOME':'.','OMP_NUM_THREADS':'1'}

def run(simc, profile, options, *, mode='off', actor=None, base=None, trace=False, timeout=900):
    """Return native JSON plus compact traces from two separately instrumented layers."""
    simc,profile=Path(simc).resolve(),Path(profile).resolve()
    env=clean_env()
    require(mode in ('off','observe','teacher','pure','mixed'),'unsupported mode')
    require((actor is not None)==(mode in ('pure','mixed')),'policy and mode disagree')
    if mode!='off':
        env.update(RELAY_MODE=mode,RELAY_SUMMARY='summary.tsv')
    if actor is not None:
        env.update(RELAY_POLICY=str(Path(actor).resolve()),RELAY_TEMPERATURE='0')
    if trace:
        env['RELAY_TRACE']='trace.tsv'
    if base is not None:
        env.update(RELAY_PAIR_BASE=str(base),RELAY_PAIR_LOG='paired.tsv')
    args=[str(simc),str(profile),*options,'json=run.json,version=2,full_states=1']
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='relay-trial-') as tmp:
        cwd=Path(tmp)
        r=subprocess.run(args,cwd=cwd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
                         text=True,timeout=timeout,check=False)
        require(r.returncode==0 and (cwd/'run.json').exists(), f'SimC failed {r.returncode} {r.stderr[-700:]}')
        rep=json.loads((cwd/'run.json').read_bytes())['sim']
        def raw(name):
            return (cwd/(name+'.tsv')).read_text()
        summary=list(csv.DictReader(io.StringIO(raw('summary')),delimiter='\t')) if mode!='off' else []
        paired=[]
        if base is not None:
            for line in raw('paired').splitlines():
                i,s,elapsed,dmg,dps=line.split('\t')
                paired.append((int(i),int(s),float(elapsed),float(dmg),float(dps)))
        trace_text=raw('trace') if trace else None
    elapsed=time.monotonic()-start
    return rep,summary,paired,trace_text,r.stderr.strip().splitlines(),elapsed

def controls(rep):
    p=rep['players'][0]
    return {'player':{k:p[k] for k in PLAYER_CONTROLS if k in p},
            'settings':rep['options'],'overrides':rep['overrides'],'buffed':p['collected_data']['buffed_stats']}

def check_scene(rep,scene:Scene,count):
    require(len(rep['players'])==1 and len(rep['targets'])==scene.targets,'actors or target count mismatch')
    p=rep['players'][0]
    require(p['talents']==CONFIG['talents'][scene.talent] and p['specialization']=='Subtlety Rogue'
            and p['dbc']['Live']['wow_version']==CONFIG['game'] and p['race']=='dwarf' and p['level']==90,'character mismatch')
    o=rep['options']
    require(o['fight_style']=='Patchwerk' and o['fixed_time'] and o['vary_combat_length']==0
            and o['max_time']==scene.seconds and o['target_error']==0 and o['threads']==1 and not o['deterministic']
            and o['desired_targets']==scene.targets,'scenario altered')
    require(p['collected_data']['dps']['count']==count and o['iterations']==count+1,'sample count mismatch')
    if not scene.heldout:
        stats=p['collected_data']['buffed_stats']['stats']
        ratings=CONFIG['base_ratings'].copy()
        # This MID2 configuration has a fixed +165 buffed crit bonus.
        ratings['crit_rating']+=165
        if scene.gear:
            ratings['crit_rating']-=CONFIG['delta']
            ratings[CONFIG['transfer_to'][scene.gear]]+=CONFIG['delta']
        require(all(stats.get(k,0)==v for k,v in ratings.items()),'buffed rating control violated')
        require(stats['attack_power']==2949 and stats['armor']==1198,'primary stat or armor changed')

def close(a,b):
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-7)

def samples(summary,paired,base,n,mode,seconds):
    require(len(summary)==len(paired)==n,'unmatched sample counts')
    values=[]
    counts=Counter()
    for i,(s,pair) in enumerate(zip(summary,paired),1):
        it,seed,elapsed,dmg,dps=pair
        require(int(s['iteration'])==it==i and int(s['seed'])==seed==base+i,'seed drift or sample order changed')
        require(s['mode']==mode and int(s['fallback'])==0,'unexpected mode or fallback')
        require(mode=='mixed' or int(s['delegated'])==0,'decision delegated to rules')
        if mode in ('pure','mixed'):
            require(int(s['decisions'])>0,'policy inactive')
            require(sum(int(v) for k,v in s.items() if k.startswith('action_'))==int(s['decisions']),'inconsistent action count')
        require(close(float(s['duration']),elapsed) and abs(elapsed-seconds)<=0.01,'duration mismatch')
        require(close(float(s['damage']),dmg) and close(dmg/elapsed,dps)
                and close(float(s['dps']),dps) and math.isfinite(dps) and dps>=0,'DPS audit failed')
        values.append((seed,dps))
        counts.update({k:int(v) for k,v in s.items() if k.startswith('resolved_') or k in
                       ('decisions','wait','fixed','delegated','fallback','forced','foreground','off_gcd','while_casting')})
    return values,dict(counts)

def arm(simc,profile,scene,seed,count,actor=None,mode=None):
    mode=mode or ('observe' if actor is None else 'pure')
    report,summary,logs,_,messages,elapsed=run(simc,profile,scene.options(seed,count),mode=mode,actor=actor,base=seed,
                                              timeout=max(300,count*2))
    check_scene(report,scene,count)
    values,counts=samples(summary,logs,seed,count,mode,scene.seconds)
    native=report['players'][0]['collected_data']['dps']
    require(close(fmean(r[1] for r in values),native['mean']),'summary not equal to native player mean')
    require(close(report['statistics']['raid_dps']['mean'],native['mean']),'raid vs player mismatch')
    cd=report['players'][0]['collected_data']
    return values,{'mode':mode,'wall_sec':elapsed,'control_sha256':digest(controls(report)),
                   'mean':native['mean'],'sd':native.get('std_dev'),'events':counts,'warnings':messages[:6],
                   'gear_sha256':digest(report['players'][0]['gear']),
                   'stats':cd['buffed_stats']['stats'],
                   'action_counts':{a['name']:a['num_executes']['mean'] for a in report['players'][0].get('stats',[])
                                    if isinstance(a.get('num_executes'),dict) and 'mean' in a['num_executes']}}

def compare(simc,profiles,scene,seed,count,actor,*,alternative=None,reverse=False):
    p=scene.profile(profiles)
    require((alternative is None)!=(actor is None),'use one actor or one distinct development APL')
    def baseline():return arm(simc,p,scene,seed,count)
    def candidate():return arm(simc,alternative or p,scene,seed,count,actor)
    if reverse:
        rhs,cand=candidate()
        lhs,ref=baseline()
    else:
        lhs,ref=baseline()
        rhs,cand=candidate()
    require(ref['control_sha256']==cand['control_sha256'],'arms differ in controls')
    require([s for s,_ in lhs]==[s for s,_ in rhs],'seeds unpaired')
    values=[(s,x,y) for (s,x),(_,y) in zip(lhs,rhs)]
    return values,{'reference':ref,'challenger':cand,'scene':scene.key,'seed':seed,'count':count,'reversed':reverse}
