"""Versioned profiles, development splits and pinned acceptance scenarios."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).parent/'config/subtlety.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
PROFILES = ROOT/'build/relay-simc-src/profiles'
GEAR_SLOTS = ('head','neck','shoulders','back','chest','wrists','hands','waist','legs','feet',
              'finger1','finger2','trinket1','trinket2','main_hand','off_hand')
COMBAT = ('threads=1','target_error=0','fixed_time=1','vary_combat_length=0','fight_style=Patchwerk',
          'deterministic=0','report_details=1')
def require(ok, reason):
    if not ok: raise ValueError(reason)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def write_json(path, obj):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def plain_fields(text):
    return dict(line.split('=',1) for line in text.splitlines() if '=' in line and not line.startswith('#'))

def base_path(profiles=PROFILES):
    return Path(profiles)/CONFIG['profile']

def materialize(profiles, out):
    """Keep all non-gear decisions byte identical. G1 to G3 use SimC stat overrides."""
    profiles,out = Path(profiles), Path(out)
    out.mkdir(parents=True,exist_ok=True)
    for name,want in CONFIG['profiles'].items():
        require(sha(profiles/name)==want, f'unexpected upstream profile {name}')
    base=base_path(profiles).read_text()
    fields=plain_fields(base)
    require(fields.get('spec')=='subtlety' and fields['talents']==CONFIG['talents'][0],'base is not MID2 Subtlety')
    require(plain_fields((profiles/CONFIG['unseen_gear_only'][0]).read_text())['talents']==CONFIG['talents'][1],'unexpected alternate talent source')
    require({k:int(re.search(r'^# gear_'+k+r'=(\d+)$',base,re.M)[1]) for k in CONFIG['base_ratings']}==CONFIG['base_ratings'],'unexpected baseline ratings')
    desc=[]
    for i,source in enumerate([CONFIG['profile']]+CONFIG['unseen_gear_only']):
        gid=[0,4,5][i]
        alternate=(profiles/source).read_text()
        items=plain_fields(alternate)
        wanted={k:items[k] for k in GEAR_SLOTS}
        if gid:
            lines=[(k+'='+wanted[k] if (k:=s.split('=',1)[0]) in wanted else s)
                   for s in base.split('# Gear Summary')[0].splitlines()]
            # Summary is a comment. Never leave the old item levels on a holdout.
            text='\n'.join(lines).rstrip()+'\n'
        else:
            text=base
        actual=plain_fields(text)
        require({k:actual[k] for k in GEAR_SLOTS}==wanted,'equipment splice failed')
        require({k:v for k,v in actual.items() if k not in wanted}==
                {k:v for k,v in fields.items() if k not in wanted},'non-equipment splice detected')
        require([s for s in base.splitlines() if s.startswith('actions')]==
                [s for s in text.splitlines() if s.startswith('actions')],'APL changed')
        p=out/f'G{gid}.simc'
        p.write_text(text)
        desc.append({'gear':gid,'simc':p.name,'sha256':sha(p),'source':source,'slots':wanted,
                     'source_item_level':float(re.search(r'^# gear_ilvl=([\d.]+)',alternate,re.M)[1])})
    require(len(set(digest(d['slots']) for d in desc))==3,'duplicate loadout')
    require(sha(out/'G0.simc')==CONFIG['profiles'][CONFIG['profile']],'G0 must be byte identical')
    write_json(out/'manifest.json',{'profiles':desc,'config_hash':digest(CONFIG)})
    return desc

@dataclass(frozen=True,order=True)
class Scene:
    gear:int
    talent:int
    targets:int
    seconds:int

    def __post_init__(self):
        require(self.gear in range(6) and self.talent in range(2)
                and self.targets in CONFIG['targets'] and self.seconds in CONFIG['durations'],'invalid scene')

    @property
    def key(self):
        return f'G{self.gear}-T{self.talent}-N{self.targets}-D{self.seconds}'

    @property
    def heldout(self):
        return self.gear>=4

    def profile(self, directory):
        return Path(directory)/('G0.simc' if self.gear<4 else f'G{self.gear}.simc')

    def build_options(self):
        options=[]
        if self.talent: options.append('talents='+CONFIG['talents'][self.talent])
        if 1<=self.gear<=3:
            dest=CONFIG['transfer_to'][self.gear]
            base=CONFIG['base_ratings']
            options+=['gear_crit_rating='+str(base['crit_rating']-CONFIG['delta']),
                      'gear_'+dest+'='+str(base[dest]+CONFIG['delta'])]
        return options

    def options(self,seed,pairs):
        require(isinstance(seed,int) and seed>0 and isinstance(pairs,int) and pairs>0,'invalid seed or count')
        return [*self.build_options(),*COMBAT, f'desired_targets={self.targets}',f'max_time={self.seconds}',
                f'seed={seed}',f'iterations={pairs+1}']

def scenarios(which):
    gate=CONFIG['first_gate']
    if which=='first':
        ranges=(gate['gear'],gate['talents'],gate['targets'])
    elif which in ('development','full','heldout'):
        ranges=({'development':range(4),'full':range(6),'heldout':range(4,6)}[which],
                range(len(CONFIG['talents'])),CONFIG['targets'])
    else: raise ValueError('invalid scenario set')
    return [Scene(*r) for r in product(*ranges,CONFIG['durations'])]

def inventory(profiles=PROFILES):
    """Report roster gaps without assigning unofficial fallbacks to MID2."""
    profiles=Path(profiles)
    excluded={'BLOOD','GUARDIAN','VENGEANCE','PROTECTION','BREWMASTER',
              'RESTORATION','PRESERVATION','HOLY','MISTWEAVER','DISCIPLINE'}
    enum=(profiles.parent/'engine/dbc/generated/sc_specialization_data.inc').read_text()
    all_dps={name:int(sid) for name,sid in re.findall(r'^  ([A-Z_]+)\s+= (\d+)',enum,re.M)
             if not name.startswith(('SPEC_', 'PET_')) and name.split('_')[-1] not in excluded}
    specs={key:{'spec_id':sid,'MID2':[],'MID1':[],'requires_team_metric':key=='EVOKER_AUGMENTATION'}
          for key,sid in all_dps.items()}
    for stage in ('MID2','MID1'):
        for p in sorted((profiles/stage).glob('*.simc')):
            text=p.read_text()
            d=plain_fields(text)
            if d.get('role') not in {'attack','spell'}:continue
            cls=next(iter(d)).upper().replace('DEATHKNIGHT','DEATH_KNIGHT').replace('DEMONHUNTER','DEMON_HUNTER')
            name=cls+'_'+d['spec'].upper()
            require(name in specs,f'no specialization match {p.name}')
            specs[name][stage].append({'file':p.name,'sha256':sha(p)})
    return {'engine':CONFIG['source'],'specializations':specs,'total_dps':len(specs),
            'mid2_count':sum(bool(r['MID2']) for r in specs.values()),
            'mid2_profiles':sum(len(r['MID2']) for r in specs.values()),
            'unavailable':[k for k,r in specs.items() if not r['MID2']]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profiles',type=Path,default=PROFILES)
    p.add_argument('--out',type=Path,default=ROOT/'out/benchmark/controls')
    a=p.parse_args()
    materialize(a.profiles,a.out/'profiles')
    roster=inventory(a.profiles)
    write_json(a.out/'roster.json',roster)
    with (a.out/'scenarios.csv').open('w',newline='') as file:
        wr=csv.writer(file)
        wr.writerow(['scene','gear','talent','targets','seconds','heldout','first_gate','profile','overrides'])
        for s in scenarios('full'):
            wr.writerow([s.key,s.gear,s.talent,s.targets,s.seconds,int(s.heldout),int(s in scenarios('first')),
                         s.profile('.').name,' '.join(s.build_options())])
    print('Pinned',len(scenarios('full')),'scenes',len(scenarios('heldout')),'held-out')
    print('MID2',roster['mid2_count'],'/',roster['total_dps'],'DPS specs',roster['mid2_profiles'],'profiles')
    print('Missing',*roster['unavailable'])
if __name__=='__main__': main()
