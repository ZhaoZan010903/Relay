"""Validate score evidence and build one release selection per specialization.

Input table maps each spec to a single fixed trial and replay folder. The table
may include links to diagnostic/retired candidates without pooling their data.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from statistics import fmean

from .scenarios import CONFIG,ROOT,Scene,require,sha,scenarios,write_json
from .trial import read,load_commit

NAMES={
 'rogue_subtlety':'敏锐潜行者','rogue_assassination':'奇袭潜行者','rogue_outlaw':'狂徒潜行者',
 'priest_shadow':'暗影牧师','hunter_beast_mastery':'野兽控制猎人','hunter_marksmanship':'射击猎人',
 'hunter_survival':'生存猎人','mage_arcane':'奥术法师','mage_frost':'冰霜法师','mage_fire':'火焰法师',
 'paladin_retribution':'惩戒圣骑士','death_knight_frost':'冰霜死亡骑士','death_knight_unholy':'邪恶死亡骑士',
 'shaman_elemental':'元素萨满祭司','shaman_enhancement':'增强萨满祭司','warrior_arms':'武器战士',
 'warrior_fury':'狂暴战士','monk_windwalker':'踏风武僧','warlock_affliction':'痛苦术士',
 'warlock_destruction':'毁灭术士','warlock_demonology':'恶魔学识术士','druid_feral':'野性德鲁伊',
 'demon_hunter_havoc':'浩劫恶魔猎手','demon_hunter_devourer':'吞噬恶魔猎手',
 'druid_balance':'平衡德鲁伊','evoker_devastation':'湮灭唤魔师','evoker_augmentation':'增辉唤魔师',
}
EXTRA={'druid_balance','evoker_devastation','evoker_augmentation'}
MAIN='rogue_subtlety'
COLUMNS=('scene','pairs','baseline','actor','gain','batch_gains','relative_sd',
         'lower_dps','lower_over_base','passed')


def describe(folder,spec,check_batches=True):
    folder=Path(folder)
    p=load_commit(folder/'plan.json')
    r=load_commit(folder/'report.json')
    audit=read(folder/'audit.json')
    meta=p.get('configuration',{})
    formal=p['purpose']=='blind'
    require(p['kind']==r['kind']=='pure' and audit['audit_passed'] and audit['engine_checked']
            and audit['plan']==r['plan_hash']==sha(folder/'plan.json')
            and audit['report']==sha(folder/'report.json') and
            audit['actor']==p['actor']==r['actor_hash']==sha(folder/'actor.rly') and
            p['purpose']==r['purpose']==audit['purpose'] and p['source']==r['source']==CONFIG['source'] and
            r['qualified']==audit['qualification'],'bad evidence for '+spec)
    require((p['purpose'],p['suite']) in [('dev','first'),('dev','development'),('blind','first'),('blind','full')],
            'unsupported selection')
    require(audit['events']['fallback']==audit['events']['delegated']==0,'not standalone')
    if spec==MAIN:require(not meta,'expected primary Subtlety actor')
    else:
        require(meta['spec']==spec and bool(meta.get('experimental',False))==(spec in EXTRA)
                and (meta['metric']=='raid_dps')==(spec=='evoker_augmentation') and
                audit['unlock_checked'] and audit['qa_checked'],'unverified specialization')
    require(spec not in EXTRA or (not formal and p['suite']=='first'),'illegitimate experimental scope')
    if formal:
        require(audit['pilot_checked'] and (p['suite']!='full' or audit['prior_checked']),
                'missing pilot or gate')
    cases=scenarios(p['suite'])
    rows=[{k:d[k] for k in COLUMNS}for d in r['rows']]
    require([s.key for s in cases]==[d['scene']for d in rows] and
            sum(d['pairs'] for d in rows)==r['pairs']==audit['pairs'] and
            len(rows)==audit['cells'],'incomplete schedule')
    if check_batches:
        files=r['batch_hashes']
        require(len(files)==audit['batch_files']==len(rows)*(3 if formal else 1),'missing batches')
        for name,h in files.items():
            require(Path(name).name==name and sha(folder/'batches'/name)==h,'damaged batch '+name)
    require((r['qualified']==all(x['passed']for x in rows)) if formal else
            r['qualified'] is None and all(x['passed'] is None for x in rows),'wrong clearance')
    return {'key':spec,'name':NAMES[spec],'trial':folder.name,'experimental':spec in EXTRA,
            'team':spec=='evoker_augmentation','profile':meta.get('main_profile',CONFIG['profile']),
            'formal':formal,'scope':p['suite'],'qualified':r['qualified'],'model':p['actor'],
            'engine':p['engine'],'proof':audit['report'],'decisions':audit['events']['decisions'],
            'rows':rows,'cells':len(rows),'pairs':r['pairs'],'delta':meta.get('delta',CONFIG['delta']),
            'mean':fmean(x['gain']for x in rows),'worst':min(x['gain']for x in rows),
            'positive':sum(x['gain']>0 for x in rows),'threshold':sum(x['gain']>=.005 for x in rows),
            'passed':sum(x['passed'] for x in rows) if formal else None}


def select(d,manifest,check_batches=True):
    items=read(manifest)
    require(set(items)==set(NAMES),'expected 27 names')
    records=[]
    for spec in NAMES:
        selection=items[spec]
        row=describe(d/selection['trial'],spec,check_batches)
        if 'replay' in selection:
            proof=read(d/selection['replay']/'replay.json')
            require(proof['spec']==spec and proof['weights']==row['model'] and proof['engine']==row['engine']
                    and not proof['differences'],'demo/actor mismatch')
            row.update(replay_actions=proof['action_count'],replay_fights=len(proof['fights']))
        records.append(row)
    return records


def first(d):
    table={MAIN:{'trial':'blind/round-01','replay':'replays/extended/'+MAIN}}
    for trial in sorted((d/'m9-dev').glob('*')):
        if not trial.name.startswith(('assassination-1','first-set-','extra-set-')):continue
        meta=load_commit(trial/'plan.json')['configuration']
        spec=meta['spec']
        require(spec not in table,'more than one initial actor')
        table[spec]={'trial':trial.relative_to(d).as_posix(),
                     'replay':'replays/'+('study-extra/' if spec in EXTRA else 'extended/')+spec}
    require(set(table)==set(NAMES),'incomplete first panels')
    return table


def export_csv(records,dest):
    """Use one row for every planned condition, including unrun conditions."""
    with Path(dest).open('w',newline='',encoding='utf-8-sig')as f:
        writer=csv.writer(f)
        writer.writerow(['专精','英文标识','配置来源','比较指标','批次类型','场景','装备档','天赋','目标数',
                         '时长（秒）','配对数','原版 DPS','模型 DPS','相对变化（%）','均值达到 +0.5%','配对标准差/基准（%）',
                         '第 1 批变化（%）','第 2 批变化（%）','第 3 批变化（%）',
                         '校正单侧下界（DPS）','校正单侧下界/基准（%）','正式判定','权重 SHA-256','报告 SHA-256'])
        for v in records:
            rows={row['scene']:row for row in v['rows']}
            for s in scenarios('first' if v['experimental'] else 'full'):
                r=rows.get(s.key)
                mark='正式盲测' if v['formal'] else '开发测试'
                if r is None:mark='未测试'
                fixed=[v['name'],v['key'],'补充配置'if v['experimental']else '官方 MID2',
                       '五人总 DPS'if v['team']else '个人 DPS',mark,s.key,'G'+str(s.gear),'T'+str(s.talent),s.targets,s.seconds]
                if r is None:
                    reason='保留配装未启封' if s.heldout else '未覆盖'
                    writer.writerow([*fixed,*(['']*11),reason,v['model'],v['proof']])
                    continue
                batch=[round(x*100,6)for x in r['batch_gains']]
                result=('通过' if r['passed'] else '未通过') if v['formal'] else '不作正式判定'
                writer.writerow([*fixed,r['pairs'],round(r['baseline'],5),round(r['actor'],5),round(100*r['gain'],6),
                                 '是' if r['gain']>=.005 else '否',round(r['relative_sd']*100,6),
                                 *batch,*(['']*(3-len(batch))),round(r['lower_dps'],6),
                                 round(100*r['lower_over_base'],6),result,v['model'],v['proof']])
