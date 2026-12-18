"""Pre-motion direction ablation with sealed native centring previews and rigid rotation tests."""
from contextlib import chdir
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_pair_heading as camera
import phase4_third_center_preview as centre
from phase4_third_center_preview import (ROOT,HOME,DATA,TRIALS,SLOTS,KEYS,first,load_slot,read,sha,
                                         check,emit,lock,prior,joint,OFFSETS)
from phase4_early_wall_replay import old,visible,chain,replay,sensor,ROTATIONS,logic

ID = 'phase4_pair_heading_v1'
OUT = DATA/ID
BASE = HOME/centre.ID
PIN = '16548f8ebf58687fcda6563125a65125ffb7c3fa641ad2547b3c8c3c99f67dc2'
MODES = ('single','cross','leave')


def plan():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==centre.plan() and
          read(BASE/'summary.json')['scores']==sha(BASE/'scores.json') and
          read(BASE/'summary.json')['lock']==sha(BASE/'lock.json'),'changed centring study')
    files = [Path(__file__),Path(camera.__file__),Path(centre.__file__),BASE/'summary.json',
             BASE/'start.json',BASE/'scores.json',BASE/'lock.json']
    return dict(id=ID,prior=PIN,slots=SLOTS,trials=TRIALS,rotations=list(ROTATIONS),
        modes=list(MODES),sources={**centre.plan()['sources'],
                                   **{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='After V11, include all V2-V11 attempts and every complete third near pair, '
               'without using a later exposure. Compare single near vetoes, all cross-pose '
               'pairs and leaving out each view in turn. Each mode must pass the corrected '
               'near pair, all four together, raw pairwise spread, revised residual, drift '
               'and spread under the same 2 degree limit. Use the locked V11 plus physical '
               'bisector proposal and existing centring preview. All common commands must be '
               'identical. Rotate the observed axes and neutral chord by the same signed '
               'angles as the preceding study. Reuse a frozen sweep only for an identical '
               'sealed preview. Score any new preview on original topology at step 375. '
               'Single is the comparator. Require no lost single placements, at least one '
               'gain, zero geometrically invalid direction approvals, no missing previews '
               'and all nominal sweeps correct. Prefer cross-pose if both pass. Report '
               'lateral sensitivity separately. Repeated samples do not qualify a controller.')


def predict_one(name,slot,constants,settings,frozen):
    folder,files,d,station = load_slot(name,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check(not frozen,'missing candidate')
        return {}
    cycle = d['cycles']['2']
    images,shots,obs = {},[],[]
    R = np.asarray(station['cam_R'])
    for k in KEYS:
        frame = cycle['images'][k]
        o = chain.path.observe(frame,d[k],station,settings[0],'near')
        with patch.dict(replay.old.host.packet.VIEWS,work=sensor.window.VIEW):
            pixels = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for a in pixels:
            a.flags.writeable = False
        check(replay.old.optics.fingerprint(pixels)==o['digest'] and
              cycle['hold'][k]['timing']['functional'],'unverified exposure')
        m = sensor.measure(pixels,constants)
        check(frame['result'].get('direction_wall',m)==m,'changed wall')
        images[k] = dict(frame,result=dict(frame['result'],direction_wall=m))
        shot = camera.measurement(images[k],o,R)
        shots.append(dict(shot,key=k,raw=o['v'].tolist()))
        obs.append(o)
    ref = chain.adjustment.reference.reference(d['observations']['settled'],station)
    view = dict(cycles={'2':dict(images=images,approach=cycle['approach'])},
                observations=dict(settled=d['observations']['settled']),**{k:d[k] for k in KEYS})
    args = view,2,station,*settings,read(folder.parent/'registration.json')['binding']['settings']
    rows = {}
    for mode in MODES:
        fn = logic.estimate if mode=='single' else partial(camera.estimate,mode=mode)
        with patch.object(old,'material',fn):
            tests = [old.decision(cycle['approach'],obs,ref,shots,a) for a in ROTATIONS]
        try:
            proof = joint.alternative(*args) if mode=='single' else camera.near(*args,mode=mode)
        except ValueError as exc:
            proposal = dict(error=str(exc))
        else:
            check(tests[0]['wall'] and proof['digests']==[s['digest'] for s in shots],
                  'unverified command')
            proposal = dict(candidate=proof['candidates'][-1],clearance_mm=proof['min_clearance_mm'])
        preview = centre.predict_one(name+'/'+slot,dict(bisector=proposal),*settings[:2])['preview']
        rows[mode] = dict(tests=tests,proposal=proposal,preview=preview)
    check(rows['single']['preview']==frozen['preview'],'changed benchmark')
    plans = [v['proposal'] for v in rows.values() if 'error' not in v['proposal']]
    check(all(p==plans[0] for p in plans),'different common proposal')
    return dict(shots=shots,modes=rows)


def predict():
    info = plan()
    check(lock(centre.OUT)==read(BASE/'lock.json'),'changed benchmark inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    frozen = read(centre.OUT/'predictions.json')
    constants,settings = first.archive.constants(),first.reach.constants()
    rows = {s+'/'+k:predict_one(s,k,constants,settings,frozen[s+'/'+k]) for s in TRIALS for k in SLOTS}
    check(info==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,item,baseline,runtime,model):
    if not item:
        return {}
    folder,files,_,_ = load_slot(*key.split('/'))
    check(all(sha(folder/k)==files[folder.name+'/'+k] for k in
              ('result.json','support.npz','uncut.json','final.json')),'different scene')
    output = {}
    for mode,v in item['modes'].items():
        tests = old.grade(key,dict(shots=item['shots'],tests=v['tests'],prepared={}))['tests']
        test = dict(tests=tests,ready='error' not in v['proposal'])
        if 'error' in v['preview']:
            test.update(error=v['preview']['error'])
        elif v['preview']==item['modes']['single']['preview']:
            test.update(sweep=baseline,reused=True)
        else:
            sweep = prior.assess(folder,dict(preview=v['preview']),runtime,model)['preview']
            test.update(sweep=sweep,reused=False)
        output[mode] = test
    return output


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TRIALS for k in SLOTS],'incomplete cohort')
    baseline = read(BASE/'scores.json')
    cases = []
    for k,c in rows.items():
        check(bool(c)==bool(baseline[k]),'changed eligibility')
        if not c:
            continue
        check(list(c)==list(MODES),'lost mode')
        for name,r in c.items():
            check([t['shift'] for t in r['tests']]==list(ROTATIONS) and
                  all(t['true_deg']==u['true_deg'] and t['valid']==(t['true_deg']<=2.) and
                      t['wall']==('wall_drift_deg' in t) and (not t['wall'] or 0.<=t['wall_drift_deg']<=2.)
                      for t,u in zip(r['tests'],c['single']['tests'],strict=True)) and
                  (not r['ready'] or r['tests'][0]['wall']),'unverified direction')
            if 'sweep' in r:
                v = r['sweep']
                check(r['ready'] and (v==baseline[k] if r['reused'] else not c['single']['ready'])
                      and v['step']==375 and .2<=v['travel_mm']<=2. and v['clearance_mm']>=.40 and
                      v['passed']==bool(v['intact'] and v['aligned'] and v['room_mm']>0.
                                        and v['tests'][0]['exact']) and
                      [t['offset_mm'] for t in v['tests']]==list(OFFSETS) and all(
                      t['exact']==(t['lost']==14 and t['prefix']==t['farthest']==t['partial']==7
                      and not t['off_centre']) for t in v['tests']),'wrong physical result')
            else:
                check(bool(r['error']),'missing test')
        cases.append(c)
    stats = {}
    for name in MODES:
        records = [c[name] for c in cases]
        tests = [t for r in records for t in r['tests']]
        shots = [r['sweep'] for r in records if 'sweep' in r]
        stats[name] = dict(ready=sum(r['ready'] for r in records),
            lost=sum(c['single']['ready'] and not c[name]['ready'] for c in cases),
            gained=sum(c[name]['ready'] and not c['single']['ready'] for c in cases),
            invalid=sum(not t['valid'] for t in tests),
            false_accepts=sum(t['wall'] and not t['valid'] for t in tests),
            false_refusals=sum(not t['wall'] and t['valid'] for t in tests),
            exact=sum(v['passed'] for v in shots),
            displaced=[sum(v['tests'][i]['exact'] for v in shots) for i in (1,2)])
    pick = next((name for name,v in stats.items() if v['gained'] and not v['lost'] and
                 not v['false_accepts'] and v['ready']==v['exact']),None)
    return dict(slots=len(rows),pairs=len(cases),stats=stats,selected=pick,passed=bool(pick),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed comparison')
    baseline = read(BASE/'scores.json')
    runtime,model = prior.old.stage.native.LuaRuntime(),first.reach.constants()[0]
    with chdir(OUT):
        rows = {k:grade(k,v,baseline[k],runtime,model) for k,v in read(OUT/'predictions.json').items()}
    info = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(info,lock=pin,scores=sha(OUT/'scores.json')))
    print(info,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
