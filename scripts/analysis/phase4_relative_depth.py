"""Paired comparison of current-frame relative ranges on all retired camera-resume attempts."""
from contextlib import chdir
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_entry_witness as cohort
import phase4_current_surface_replay as prior
import phase4_surface_channel as sensor
import phase4_dual_front as dual
import phase4_relative_bands as optical
import phase4_blade_span_replay as sweep
from phase4_current_surface_replay import ROOT,HOME,DATA,read,sha,check,emit,load_slot,a,KEYS,first,SHIFT
from phase4_entry_witness import SLOTS,TRIAL_NAMES,lock
from phase4_relative_bands import MODES

ID = 'phase4_relative_depth_v1'
OUT = DATA/ID
PIN = '3d3237467f0a0b835ee8ae327e6c1aa0f8a0c2a45b91f7102df0ef5bc7b398bf'


def plan():
    base = HOME/cohort.ID
    check(sha(base/'summary.json')==PIN and read(base/'start.json')==cohort.plan()
          and read(base/'summary.json')['scores']==sha(base/'scores.json'),'changed cohort')
    files = [Path(m.__file__) for m in (prior,sensor,sensor.rim,dual,dual.optical,optical,optical.face,
             optical.face.planar,cohort,sweep,sweep.native,a,a.path,a.adjustment)]
    files.extend([Path(__file__),base/'summary.json'])
    return dict(id=ID,cohort=PIN,studies=TRIAL_NAMES,slots=SLOTS,modes=list(MODES),shift_mm=list(SHIFT),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='All V2 to V12 attempts with both final fourth closed placements, including refusals. '
               'From each current RGB-D packet reproduce the calibrated closed blade, measured wall, '
               'lip interface and longitudinal quadratic depth. Compare the original 48 px half width, '
               '80 px, and an inverse-variance combination of non-overlapping inner and outer strips '
               'sharing one edge. Require agreement of the split depths within two propagated standard '
               'errors. Never pool frames, infer a hidden pivot, retune biases or bypass a missing '
               'original measurement. Preserve direct wall, raw tip, encoder, clearance, target and '
               'both orientation vetoes. Compare the same 0, 0.15, 0.25 and 0.35 mm shifts toward '
               'the tool on both readings. After locking, evaluate true starting geometry, gap error '
               'and two-sigma coverage of the face alone, separately from an original, frozen native '
               'sweep at the last exposure. An alternative requires full coverage, no new invalid '
               'approvals, no lost valid pairs, strictly more valid approvals and lower mean absolute '
               'gap error. Report original geometric and sweep failures separately. No motion, '
               'qualification, control decisions or independent validation on reused fixtures.')


def compare(obs,shots,model,start,end,ref,axes):
    tests = []
    for shift in SHIFT:
        last = [dict(o,front=o['front']-.001*shift*o['v'],target=o['target']-.001*shift*o['v'])
                for o in obs[2:]]
        row = dict(shift=shift)
        for mode in MODES:
            try:
                check(all(mode in m.get('bands',{}) for m in shots),'no depth')
                if mode=='split':
                    check(all(m['bands'][mode]['z']<=2. for m in shots),'strip disagreement')
                measured = [dict(m,**m['bands'][mode]) for m in shots]
                dual.check_pair(obs[:2]+last,measured,sensor.METAL_MM,model,start,end,ref,axes)
            except ValueError as exc:
                row[mode] = dict(ok=False,reason=str(exc))
            else:
                row[mode] = dict(ok=True)
        tests.append(row)
    return tests


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    model,constants = first.reach.constants()[0],first.archive.constants()
    fn = partial(optical.alternatives,bias=sensor.MATERIAL_MM)
    with (patch.object(sensor.rim.sensor,'estimate',sensor.rim.estimate),
          patch.object(prior.optical,'observe',fn),patch.object(prior,'test_cases',compare)):
        rows = {n+'/'+slot:prior.predict_one(n,slot,model,constants) for n in TRIAL_NAMES for slot in SLOTS}
    check(plan()==info,'changed study')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,value,model,runtime):
    name,slot = key.split('/')
    folder,files,d,station = load_slot(name,slot)
    eligible = 'near' in d['cycles'].get('3',{}) and all(d.get(k,{}).get('consumed') for k in KEYS)
    check(bool(value)==eligible,'incomplete observations')
    if not eligible:
        return {}
    check(all(sha(folder/k)==files[slot+'/'+k] for k in
              ('result.json','support.npz','uncut.json','final.json')),'changed scene')
    base,edges = sweep.network(folder,read(folder/'result.json'),d)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    cycle = d['cycles']['3']
    choice = cycle['near']['candidates'][-1]
    start,end = [model.pose(np.array(choice[k])) for k in ('start_q','hypothetical_q')]
    tests = [dict(v,valid=True) for v in value['tests']]
    shots = []
    for tag,m in zip(KEYS[2:],value['shots'],strict=True):
        row = d[tag]
        result = cycle['images'][tag]['result']
        check(m['key']==tag and m['digest']==row['digest'],'wrong observation')
        if 'surface' in result:
            source = {k:w for k,w in m.items() if k not in ('digest','key','bands')}
            check(result['surface']==(None if 'error' in m else source),'different native measurement')
        nodes = xyz[row['steps']-1]
        mid = nodes[7,11:13].mean(0)
        pose = model.pose(np.array(row['q']))
        for test in tests:
            state = a.adjustment.orientation(dict(axes=[u,v]),mid-.001*test['shift']*v,model,pose,end)
            test['valid'] = test['valid'] and bool(state['ok'])
        o = a.path.observe(cycle['images'][tag],row,station,model,'near')
        gap = float(1000.*((mid-pose[:,3])@v))
        tip = o['tip']-.001*sensor.METAL_MM*o['v']
        shot = dict(digest=m['digest'],step=row['steps'],actual_mm=gap,
                    wall_mm=float(1000.*((o['front']-tip)@v)),ranges={})
        for mode,b in m.get('bands',{}).items():
            point = o['front']+.001*b['delta_mm']*o['v']
            err = float(1000.*((point-mid)@v))
            shot['ranges'][mode] = dict(b,gap_mm=float(1000.*((point-tip)@v)),material_error_mm=err)
        shots.append(shot)
    first_sweep = sweep.native.sweep(runtime,model,start,nodes,edges)
    cut = sweep.native.sweep(runtime,model,end,nodes,edges)
    preview = dict(sweep.native.describe(cut,base),intact=bool(np.array_equal(first_sweep,edges.ravel())),
                   exact=bool(sweep.native.exact(cut,9)))
    return dict(shots=shots,tests=tests,preview=preview)


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in TRIAL_NAMES for s in SLOTS],'missing case')
    cases = [r for r in rows.values() if r]
    shots = [s for c in cases for s in c['shots']]
    check(len({s['digest'] for s in shots})==len(shots)==2*len(cases) and shots
          and all([t['shift'] for t in c['tests']]==list(SHIFT) for c in cases),'incomplete comparison')
    nominal = [c['tests'][0] for c in cases]
    invalid = [t for c in cases for t in c['tests'] if not t['valid']]
    stats = {}
    for mode in MODES:
        items = [(s,s['ranges'][mode]) for s in shots if mode in s['ranges']]
        errors = [abs(s['actual_mm']-v['gap_mm']) for s,v in items]
        stats[mode] = dict(measured=len(items),mae_mm=float(np.mean(errors)) if errors else None,
            face_2sigma=sum(abs(v['material_error_mm'])<=2*v['sigma_mm'] for _,v in items),
            accepted=sum(t[mode]['ok'] for t in nominal),
            gained=sum(t['valid'] and not t['current']['ok'] and t[mode]['ok'] for t in nominal),
            lost=sum(t['valid'] and t['current']['ok'] and not t[mode]['ok'] for t in nominal),
            false_accepts=sum(t[mode]['ok'] for t in invalid),
            new_false=sum(t[mode]['ok'] and not t['current']['ok'] for t in invalid))
    candidates = [k for k,s in stats.items() if s['measured']==len(shots) and not s['lost']
                  and not s['new_false'] and s['gained'] and s['mae_mm']<stats['current']['mae_mm']]
    return dict(slots=len(rows),pairs=len(cases),shots=len(shots),invalid=len(invalid),
                nominal_valid=sum(t['valid'] for t in nominal),stats=stats,candidates=candidates,
                frozen_exact=sum(c['preview']['exact'] and c['preview']['intact'] for c in cases),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    model,runtime = first.reach.constants()[0],sweep.old.stage.native.LuaRuntime()
    with chdir(OUT):
        rows = {k:grade(k,v,model,runtime) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
