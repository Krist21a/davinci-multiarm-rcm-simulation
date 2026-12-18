"""Check a previously chosen second-stroke method on fresh V6 positions without moving the robot."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_second_registration_replay as joint
import phase4_second_bite_control as control
import run_phase4_visual_resume_v6 as exp
from phase4_second_registration_replay import ROOT,HOME,DATA,SLOTS,first,read,sha,emit,check,replay

ID = 'phase4_second_transfer_v1'
OUT = DATA/ID
MODES = ('original','length')
FOLDER = HOME/exp.ID
RAW = FOLDER/'resume'
PARENT = HOME/joint.ID


def registration():
    report = read(RAW/'summary.json')
    check(sha(RAW/'summary.json')=='b475b758515ce45376f1d3273ff8466355a3c54bceaf91aa8bdd940382d73afc'
          and sha(RAW/'scores.json')==report['scores'] and sha(FOLDER/'lock.json')==report['physical']
          and sha(PARENT/'summary.json')=='a4a9263beb3c08c2ea8c4d8fff326b0955882a7aef2d8d6712554b7898b435c9'
          and read(PARENT/'summary.json')['chosen']==MODES[-1]
          and sha(exp.SPEC)==exp.PIN and read(exp.SPEC)['inherit']=='phase4_visual_resume_v4',
          'changed registered trials')
    files = [Path(__file__),Path(joint.__file__),Path(joint.local.__file__),Path(control.__file__),
             Path(joint.native.__file__),joint.native.initial.TISSUE,exp.SPEC,RAW/'summary.json',
             PARENT/'summary.json']
    return dict(id=ID,slots=SLOTS,modes=list(MODES),study=exp.ID,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Exploratory transfer after observing a partial second closure. All V6 slots, '
               'no replacement. Recompute baseline and the registered length variant from the two '
               'original pre-adjustment observations. Require exact baseline reproduction. Report '
               'original staged checks and an estimate with the same measured visual error translated '
               'to the candidate start. No later readings enter planning. Seal before scoring the frozen '
               'second arrival with the native blade sweep, same alignment, no new damage at start, '
               'positive clearance and exactly ten central losses. List each missing or extra bond. '
               'No assumption that the hypothetical new pictures or later steps would succeed.')


def staged(d,station,model,p):
    obs = [control.reading(d,k,i,station,model) for i,k in enumerate(control.NEAR+control.STAGED)]
    ref = control.adjustment.reference.reference(d['observations']['settled'],station)
    axes = control.consensus(obs)
    start,end = [model.pose(np.asarray(p[k])) for k in ('start_q','hypothetical_q')]
    a = d['adjustment']['proposal']['choice']
    delta = start[:,3]-model.pose(np.array(a['start_q']))[:,3]
    views = []
    for o in obs[2:]:
        seen = start.copy()
        seen[:,3] = o['tip']+delta
        good = all(control.clearance(model,pose,o['front'],o['v'])>=.40 and all(
                control.adjustment.orientation(dict(axes=basis),o['front'],model,pose,end)['ok']
                for basis in (ref['axes'],axes)) for pose in (start,seen))
        good &= (end[:,3]-start[:,3])@o['v']>0. and control.distance(end[:,3],o['target'])<=.40
        views.append(dict(digest=o['digest'],gap_mm=float(1000.*((o['front']-seen[:,3])@o['v'])),
                          admissible=bool(good)))
    return views


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    constants = first.reach.constants()
    rows = {}
    with patch.object(joint.local,'MODES',MODES):
        for key in SLOTS:
            proposals = rows[key] = joint.predict_one(exp.ID,key,constants)
            if proposals:
                _,_,d,station = joint.prior.load_slot(exp.ID,key)
                for item in proposals.values():
                    if 'candidate' in item:
                        item['staged'] = staged(d,station,constants[0],item['candidate'])
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def bonds(raw):
    observed = {tuple(sorted((int(a),int(b)))) for a,b,c in np.asarray(raw).reshape(-1,3) if not c}
    expected = {(11+24*i,11+24*i+j) for i in range(5) for j in (1,25)}
    return dict(missing=[list(p) for p in sorted(expected-observed)],
                extra=[list(p) for p in sorted(observed-expected)])


def measure(slot,plans,runtime,model):
    if not plans:
        return {}
    folder = exp.OUT/slot
    result = joint.assess(folder,plans,runtime,model)
    _,edges,_ = joint.network(folder)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz = z['nodes'][298]
    for mode,p in plans.items():
        if 'candidate' not in p:
            continue
        end = model.pose(np.array(p['candidate']['hypothetical_q']))
        cut = joint.native.sweep(runtime,model,end,xyz,edges)
        record = result['results'][mode]
        record.update(staged=p['staged'],**bonds(cut))
        if mode=='original':
            _,files,d,_ = joint.prior.load_slot(exp.ID,slot)
            if d['closures']==2:
                check(sha(folder/'final.json')==files[slot+'/final.json'] and
                      np.array_equal(np.asarray(read(folder/'final.json')).ravel(),np.asarray(cut).ravel()),
                      'different actual bonds')
    return result


def summarize(rows):
    check(list(rows)==SLOTS,'changed slots')
    signed = read(RAW/'scores.json')
    counts = {m:dict(exact=0,staged=0,both=0) for m in MODES}
    for slot,case in rows.items():
        check(bool(case)==(signed[slot]['closures']>=2),'missing executed closure')
        if not case:
            continue
        check(list(case['results'])==list(MODES),'missing method')
        for mode,r in case['results'].items():
            if 'error' in r:
                check(mode!='original' and not r['passed'],'failed original')
                continue
            t = r['tests'][0]
            shots = r['staged']
            admissible = all(v['admissible'] for v in shots)
            check(len(shots)==len(set(v['digest'] for v in shots))==2 and
                  t['offset']==[0.,0.] and t['exact']==(not r['missing'] and not r['extra'])
                  and t['lost']==10-len(r['missing'])+len(r['extra'])
                  and .2<=r['travel_mm']<=2. and r['gap_mm']>=.40 and r['closed_mm']<=.40
                  and r['passed']==bool(r['intact'] and r['aligned'] and t['exact'] and t['room_mm']>0.),
                  'invalid sweep or stage')
            if mode=='original':
                actual = signed[slot]['damage']['events'][1]
                check(admissible and r['registration'] is None and r['passed']==actual['passed']
                      and case['actual']==actual['edges']==dict(prefix_rows=t['prefix'],farthest_row_end=t['farthest'],
                      farthest_partial_row_end=t['partial'],newly_dead_edges=t['lost']),'different original cut')
            else:
                check(r['registration']['mode']==mode,'wrong optical datum')
            counts[mode]['staged'] += int(admissible)
            counts[mode]['exact'] += int(r['passed'])
            counts[mode]['both'] += int(admissible and r['passed'])
    return dict(slots=len(rows),arrived=sum(bool(v) for v in rows.values()),counts=counts,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    runtime,model = joint.old.stage.native.LuaRuntime(),first.reach.constants()[0]
    with chdir(OUT),patch.object(joint,'OFFSETS',[[0.,0.]]):
        results = {k:measure(k,v,runtime,model) for k,v in read(OUT/'predictions.json').items()}
    summary = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
