"""Post hoc diagnosis of sealed support refusals. Freeze every optical read before material scoring."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

import phase4_recovery_reentry as reentry
from phase4_recovery_reentry import (ROOT,DATA,HOME,SLOTS,sha,read,emit,lock,check,photo,images,response)
import phase4_second_reserve as reserve
import phase4_native_inner_pair as optical
import phase4_support_resume_stopped as stopped

exp = stopped.exp
ID = 'phase4_native_inner_v1'
OUT = DATA/ID
PIN = 'd5ca3d1c9d865d677321c8e8fe922f11283da8b7e27836a7a85af7f0fe30d397'
GROUPS = dict(reentry.GROUPS,**{exp.ID:PIN})
KEYS = [g+'/'+n for g in GROUPS for n in SLOTS]


def plan():
    p = HOME/exp.ID
    q = p/'recovery'
    s = read(q/'summary.json')
    check(sha(q/'summary.json')==PIN and s['physical']==sha(p/'lock.json')==stopped.RAW
        and s['lock']==sha(q/'lock.json')==stopped.VISION and sha(q/'scores.json')==s['scores']
        and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
        and s['verified']==0 and s['exact']==6 and s['exposures']==4,'different integrated run')
    paths = [Path(m.__file__) for m in (reentry,images,images.base,images.physical,response,stopped,
        optical,optical.transverse,optical.local,reserve,reserve.policy,reserve.stage,reserve.native)]
    paths.extend([Path(__file__),reserve.native.initial.TISSUE,ROOT/'scripts/learn/phase4_hold_alignment_worker.py',
        ROOT/'scripts/learn/s1b_planes_v4.py',ROOT/'scripts/vision/phase4_plain_read.py'])
    return dict(id=ID,groups=GROUPS,parent=reentry.plan(),sources={f.relative_to(ROOT).as_posix():sha(f) for f in paths},
       design='Post hoc investigation of the V1 missing inner support. Include every recovery exposure '
       'of V9 to V11 and V1. Compare paired HD flow filtering with fresh native depth on the two '
       'independently observed inner contours, without substituting any missing depth. Preserve the outer '
       'points, jaw veto, corner, both axes and dispersion. Report stand-alone pull calls, three sign '
       'conflicts and only consider extra calls on joint missing observations. No confirmation or '
       'veto override. Require retention of every prior correct pull, at least one additional correct '
       'pull and no false pulls or conflict acceptances. A positive screen only motivates held-out '
       'optical testing. No motion or qualification. Reapply the frozen second-placement comparison '
       'to all four V1 slots and inspect same-row native visibility of stopped views after sealing.')


def history(key):
    p,files,d = images.base.history(key)
    folder = p.parent/'recovery'
    check(sha(folder/'lock.json')==sha(HOME/p.parent.name/'recovery/lock.json')
          and read(folder/'lock.json')==lock(folder),'unsealed optical replay')
    records = read(folder/'predictions.json')[p.name]
    if p.parent.name==exp.ID:
        records = records['support']
    check(list(records)==d.get('recovery',{}).get('observed',[]),'incomplete optical replay')
    return p,files,d,records


def observations(key):
    p,files,d,events = history(key)
    if not events:
        return {}
    digest = d['observations']['arrival']['digest']
    a = photo(p,files,'arrival',digest)[:2]
    result = {}
    for tag,event in events.items():
        b = photo(p,files,tag,d[tag]['digest'])[:2]
        r = event['reply']
        current = r['current']
        base = current['baseline']
        t = current['transverse']
        ids = [digest,d[tag]['digest']]
        check(t['ids']==ids and r==d[tag]['event']['reply'],'different independent measurement')
        axes = [t['u'],t['chord']]
        obs = t['result']
        fresh = optical.compare((a,b),(r['points'],base['points']),obs,axes,
                                 np.asarray(images.intrinsics(10)),images.K)
        old = current['measurement']
        both = base['measurement']['action']==obs['guarded']['action']==old['action']=='missing'
        result[tag] = dict(ids=ids,old=old,direct=fresh,both_missing=both,
                           extra=bool(both and fresh['pull']))
    return result


def predict():
    spec = plan()
    check(not OUT.exists(),'already registered')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    constants = reserve.first.reach.constants()
    rows = {k:observations(k) for k in KEYS}
    second = {s:reserve.predict_one(exp.ID+'/'+s,constants) for s in SLOTS}
    check(spec==plan(),'changed source')
    emit(OUT/'predictions.json',dict(rows=rows,second=second))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def visibility(p,files,d,nodes):
    R,t = images.work.sensor.validate_camera(read(HOME/exp.ID/'registration.json')['station'])
    views = {}
    for tag in ('near','third_post','recovery_1'):
        row = d['observations'].get(tag) if tag=='near' else d.get(tag)
        if not row:
            continue
        rgb,z = photo(p,files,tag,row['digest'])[:2]
        i = row['steps']-1
        views[tag] = dict(tick=i+1,spans=response.spans(nodes[143],nodes[i]),rays={
            str(c):[reentry.depth_test(rgb,z,x,images.K) for x in (nodes[i,4:8,c]-t)@R] for c in (1,14,22)})
    return views


def grade(pred):
    check(list(pred['rows'])==KEYS and list(pred['second'])==list(SLOTS),'changed cohort')
    scores = {}
    runtime = reserve.joint.old.stage.native.LuaRuntime()
    model = reserve.first.reach.constants()[0]
    for key,events in pred['rows'].items():
        p,files,d,original = history(key)
        shots = read(HOME/p.parent.name/'recovery/scores.json')[p.name]['recovery']['shots']
        check(list(events)==list(original) and len(shots)==len(events)
              and sha(p/'support.npz')==files[p.name+'/support.npz'],'changed shots')
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes = f['nodes']
        item = scores[key] = dict(shots={})
        for (tag,event),shot in zip(events.items(),shots,strict=True):
            tick = d[tag]['before']['tick']
            check(event['ids']==[d['observations']['arrival']['digest'],d[tag]['digest']]
                  and shot['tick']==tick and shot['measured']==event['old'],'changed series')
            m = event['direct']['width']
            actual = images.physical.grade(m,nodes[143],nodes[tick-1])
            left = response.spans(nodes[143],nodes[tick-1])['left']
            item['shots'][tag] = dict(event,tick=tick,actual=actual,left=left)
        if p.parent.name==exp.ID:
            item['views'] = visibility(p,files,d,nodes)
            with chdir(OUT):
                item['second'] = reserve.grade_one(key,pred['second'][p.name],runtime,model)
    return scores


def summarize(scores):
    check(list(scores)==KEYS,'lost registered records')
    entries = [(k,t,v) for k,row in scores.items() for t,v in row['shots'].items()]
    check(len(entries)==41 and sum(bool(r['shots']) for r in scores.values())==13,'different population')
    old = [x for x in entries if x[2]['old']['action']=='would_pull']
    new = [x for x in entries if x[2]['direct']['pull']]
    extra = [x for x in entries if x[2]['extra']]
    wrong = [[k,t] for k,t,x in new if not x['actual'] or not x['actual']['agrees']
             or x['left']['action']!='would_pull']
    lost = [[k,t] for k,t,x in old if not x['direct']['pull']]
    reverse = [v for _,_,x in entries for v in x['direct']['conflicts']]
    check(all(x['extra']==(x['both_missing'] and x['direct']['pull']) for _,_,x in entries),
          'unregistered extra call')
    cases = [r['second']['results']['first'] for r in scores.values() if r.get('second')]
    return dict(exposures=len(entries),paired_missing=sum(x['both_missing'] for _,_,x in entries),
        original_pulls=len(old),direct_pulls=len(new),correct_retained=len(old)-len(lost),lost=lost,
        wrong=wrong,additional=[[k,t] for k,t,_ in extra],conflicts=len(reverse),
        wrong_conflicts=sum(reverse),eligible=bool(extra and not wrong and not lost and not any(reverse)),
        second_available=len(cases),second_accepted=sum(x['tests'][0]['accepted'] for x in cases),
        frozen_passes=sum(x['frozen']['passed'] for x in cases),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed optical seal')
    scores = grade(read(OUT/'predictions.json'))
    result = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,scores=sha(OUT/'scores.json'),lock=pin))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    elif len(sys.argv)==3 and sys.argv[1]=='--score':
        score(sys.argv[2])
    else:
        raise ValueError('expected --predict or --score SEAL')
