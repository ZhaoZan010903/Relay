"""Freeze one actor and its paired seed schedule before running any challenge.
Development evaluations do not unlock the next milestone. Every blind round is archived.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import csv
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import statistics as stats
import time
from .scenarios import CONFIG,ROOT,PROFILES,COMBAT,Scene,digest,sha,require,scenarios,materialize,write_json
from .simulator import compare
from .statistics import SCORE,paired_summary,plan,test_power

def read(p):
    return json.loads(Path(p).read_text())

def executable_hashes():
    return {n:sha(Path(__file__).parent/n) for n in ['trial.py','simulator.py','scenarios.py','statistics.py']}

def committed(path, obj):
    Path(path).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (Path(path).parent/(Path(path).name+'.sha256')).write_text(sha(path)+'\n')

def load_commit(path):
    p=Path(path)
    require((p.parent/(p.name+'.sha256')).read_text().strip()==sha(p),'commitment digest mismatch')
    return read(p)

def freeze_run(out,simc,profiles,actor,*,purpose='dev',suite='first',count=64,seed=4000001,
               batches=1,alternative=None,pilot=None,qualified=None,subset=None,description=''):
    """Create a new immutable run. 'full' can only follow a passing first blind run."""
    out=Path(out)
    require(purpose in ('dev','blind'),'unrecognized purpose')
    formal=purpose=='blind'
    require(not out.exists(),'use a new trial directory')
    require(suite in ('first','development','full') and (formal or suite!='full'),'invalid trial scope')
    require((actor is None)!=(alternative is None),'freeze exactly one challenger')
    require(1<=batches<=10 and count>=2,'invalid mini-batch size or count')
    sponsor=None
    estimates={}
    scenes=scenarios(suite)
    if subset:
        require(not formal,'no partial blind screens')
        scenes=[s for s in scenes if s.key in set(subset)]
        require(len(scenes)==len(set(subset)),'unknown development scene')
    candidate=Path(actor or alternative)
    if formal:
        require(actor and pilot and not alternative and suite!='development','blind tests require a trained actor and pilot')
        pp=Path(pilot)
        dev=load_commit(pp/'report.json')
        pre=load_commit(pp/'plan.json')
        require(dev['plan_hash']==sha(pp/'plan.json') and pre['purpose']=='dev' and pre['kind']=='pure'
                and pre['actor']==sha(candidate) and pre['engine']==sha(simc) and pre['settings']==digest(CONFIG),
                'development pilot does not match the frozen candidate')
        require(all(r['pairs']>=60 for r in dev['rows']),'pilot too small')
        need=scenarios('first' if suite=='first' else 'development')
        require({s.key for s in need}<={r['scene'] for r in dev['rows']},'pilot must cover all accessible scenarios')
        estimates={r['scene']:r['relative_sd'] for r in dev['rows']}
        sponsor={'pilot_sha':sha(pp/'report.json')}
        batches=SCORE['batches']
        # Paired variance can depend on gear. Use the worst observed accessible gear at that
        # talent/target/time for G4 and G5. A 10 percent margin is specified before testing.
        if suite=='full':
            require(qualified is not None,'full screen requires first-screen clearance')
            first=load_commit(Path(qualified)/'report.json')
            fplan=load_commit(Path(qualified)/'plan.json')
            require(first['plan_hash']==sha(Path(qualified)/'plan.json') and fplan['purpose']=='blind'
                    and fplan['suite']=='first' and fplan['engine']==sha(simc)
                    and fplan['settings']==digest(CONFIG) and first['qualified'] and len(first['rows'])==9
                    and all(x['passed'] for x in first['rows']),'invalid first-screen clearance')
            sponsor['qualification_sha']=sha(Path(qualified)/'report.json')
        # A fresh, uniformly random block above the development range. 2^29 reserved per round.
        seed=(1<<48)+secrets.randbelow(1<<30)*(1<<29)
    else:
        require(4_000_000<=seed<1<<46,'use designated development region')
        if alternative:
            require(suite=='first','rule comparisons only supported on the nine original loadouts')
    base=seed
    blocks=[]
    for s in scenes:
        require(formal or not s.heldout,'development access to withheld gear denied')
        if formal:
            rel=estimates.get(s.key)
            if rel is None:
                require(s.heldout,'missing development estimate')
                rel=max(estimates[Scene(g,s.talent,s.targets,s.seconds).key] for g in range(4))
            rel*=1.10
            count=plan(rel,len(scenes))
        else:rel=None
        seeds=[]
        for _ in range(batches):
            seeds.append(base)
            base+=count+1
        blocks.append({'scene':dataclasses.asdict(s),'name':s.key,'n':count,'bases':seeds,
                       'design_sd_relative':rel,'power':test_power(batches*count,rel,len(scenes)) if formal else None})
    require(base-seed<1<<29 and (formal or base<1<<46),'seed area exceeded')
    out.mkdir(parents=True)
    actor_file='actor.rly' if actor else 'challenger.simc'
    shutil.copyfile(candidate,out/actor_file)
    entries=materialize(profiles,out/'profiles')
    manifest={'version':1,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'description':description,'purpose':purpose,'suite':suite,'kind':'pure' if actor else 'rules',
              'engine':sha(simc),'actor':sha(candidate),'artifact':actor_file,'settings':digest(CONFIG),
              'source':CONFIG['source'],'common':COMBAT,'score':SCORE,
              'profiles':{r['simc']:r['sha256'] for r in entries},'prerequisites':sponsor,
              'scripts':executable_hashes(),'blocks':blocks}
    committed(out/'plan.json',manifest)
    print('FROZEN',purpose,suite,'actor',manifest['actor'],'pairs',sum(len(r['bases'])*r['n'] for r in blocks),
          'plan',sha(out/'plan.json'),flush=True)
    return manifest

def verify_plan(out,simc):
    m=load_commit(out/'plan.json')
    require(m['engine']==sha(simc) and m['actor']==sha(out/m['artifact']),'binary or actor changed after freeze')
    require(m['settings']==digest(CONFIG) and m['scripts']==executable_hashes(),'benchmark changed after freeze')
    for name,h in m['profiles'].items():
        require(sha(out/'profiles'/name)==h,'profile changed after freeze')
    scenes=[Scene(**b['scene']) for b in m['blocks']]
    if m['purpose']=='blind':
        require(m['kind']=='pure' and scenes==scenarios(m['suite']) and m['suite'] in ('first','full'),'invalid blind manifest')
        for b in m['blocks']:
            require(len(b['bases'])==SCORE['batches'] and b['n']==plan(b['design_sd_relative'],len(scenes)),'re-sized blind batch')
    else:
        require(not any(s.heldout for s in scenes),'heldout development access')
    return m

def batch_file(out,block,index):
    return out/'batches'/(block['name']+f'-B{index+1}.json')

def saved_batch(p,block,index,ph):
    b=load_commit(p)
    require(b['plan_hash']==ph and b['metadata']['scene']==block['name'],'unexpected batch')
    base=block['bases'][index]
    require(b['metadata']['seed']==base and [row[0] for row in b['pairs']]==list(range(base+1,base+1+block['n'])),'bad seed or count')
    return b

def execute(out,simc,workers=1):
    out,simc=Path(out).resolve(),Path(simc).resolve()
    require(1<=workers<=64,'invalid worker count')
    m=verify_plan(out,simc)
    actor=out/m['artifact']
    ph=sha(out/'plan.json')
    (out/'batches').mkdir(exist_ok=True)
    tasks=[(block,i) for block in m['blocks'] for i in range(len(block['bases']))]
    def collect(task):
        block,index=task
        p=batch_file(out,block,index)
        if p.exists() and p.with_name(p.name+'.sha256').exists():
            saved_batch(p,block,index,ph)
            return
        scene=Scene(**block['scene'])
        base=block['bases'][index]
        values,metadata=compare(simc,out/'profiles',scene,base,block['n'],actor if m['kind']=='pure' else None,
                                alternative=actor if m['kind']=='rules' else None,reverse=bool(base%2))
        committed(p,{'plan_hash':ph,'pairs':values,'metadata':metadata})
    start=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for n,_ in enumerate(pool.map(collect,tasks),1):
            if n==1 or n%9==0 or n==len(tasks):
                print('COLLECTED',n,'/',len(tasks),round(time.monotonic()-start,2),flush=True)
    verify_plan(out,simc)
    return score(out)

def score(out):
    out=Path(out)
    ph=sha(out/'plan.json')
    m=load_commit(out/'plan.json')
    blind=m['purpose']=='blind'
    rows=[]; checksums={}
    for block in m['blocks']:
        batches=[]
        for i,_ in enumerate(block['bases']):
            p=batch_file(out,block,i)
            b=saved_batch(p,block,i,ph)
            batches.append(b['pairs'])
            checksums[p.name]=sha(p)
        r=paired_summary(batches,len(m['blocks']),blind)
        row={'scene':block['name'],**r}
        rows.append(row)
        print(block['name'],r['pairs'],round(r['baseline'],1),round(r['actor'],1),
              f"{100*r['gain']:+.3f}%  L={r['lower_dps']:+.1f}",('PASS' if r['passed'] else 'FAIL') if blind else 'DEV')
    report={'source':m['source'],'plan_hash':ph,'actor_hash':m['actor'],'purpose':m['purpose'],'kind':m['kind'],
            'batch_hashes':checksums,'qualified':all(r['passed'] for r in rows) if blind else None,
            'rows':rows,'pairs':sum(r['pairs'] for r in rows),
            'mean_scene_gain':stats.fmean(r['gain'] for r in rows),'worst_gain':min(r['gain'] for r in rows)}
    committed(out/'report.json',report)
    with (out/'summary.csv').open('w',newline='') as file:
        wr=csv.DictWriter(file,fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['dev','freeze','run','score'])
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--simc',type=Path,default=ROOT/'out/benchmark/bin/simc-v2')
    p.add_argument('--profiles',type=Path,default=PROFILES)
    p.add_argument('--actor',type=Path)
    p.add_argument('--alternative',type=Path)
    p.add_argument('--scope',choices=['first','development','full'],default='first')
    p.add_argument('--scenes',nargs='+')
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--batches',type=int,default=1)
    p.add_argument('--seed',type=int,default=4000001)
    p.add_argument('--pilot',type=Path)
    p.add_argument('--qualified',type=Path)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--description',default='')
    a=p.parse_args()
    if a.command in ('dev','freeze'):
        freeze_run(a.out,a.simc,a.profiles,a.actor,purpose='dev' if a.command=='dev' else 'blind',
                   suite=a.scope,count=a.count,seed=a.seed,batches=a.batches,alternative=a.alternative,
                   pilot=a.pilot,qualified=a.qualified,subset=a.scenes,description=a.description)
    if a.command in ('dev','run'): execute(a.out,a.simc,a.workers)
    if a.command=='score': score(a.out)

if __name__=='__main__':main()
