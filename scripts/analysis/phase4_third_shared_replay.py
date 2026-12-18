"""Compare third-stroke optical poses before frozen native scoring of the exact confirmation state."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_third_shared as joint
import phase4_early_wall_replay as prior
from phase4_early_wall_replay import (ROOT,HOME,DATA,SLOTS,KEYS,first,load_slot,check,read,sha,emit,
                                      sensor,replay,lock)
from phase4_terminal_budget_replay import OFFSETS,native,chain,old

ID = 'phase4_third_shared_v1'
OUT = DATA/ID
TRIALS = prior.TRIALS+['phase4_visual_resume_v11']
MODES = ('original','early','joint','bisector')


def plan():
    base = HOME/TRIALS[-1]
    summary = read(base/'resume/summary.json')
    check(sha(base/'resume/summary.json')=='4a5688f62889c7b7cf249837637a91cc471c5c04ba9ec5a1a18a2b17525ac520'
          and sha(base/'lock.json')==summary['physical'] and sha(base/'resume/scores.json')==summary['scores']
          and summary['early_lost']==1 and summary['verified']==2,'changed new records')
    modules = (joint,joint.live,joint.current,joint.bisector,prior,native,native.initial,chain,old,
               sys.modules[joint.ORIGINAL.__module__],sys.modules[joint.live.measurement.__module__])
    files = [Path(__file__),*[Path(m.__file__) for m in modules],base/'resume/summary.json',
             base/'resume/scores.json',base/'lock.json']
    return dict(id=ID,trials=TRIALS,slots=SLOTS,modes=list(MODES),offsets_mm=list(OFFSETS),
        sources={**prior.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Development after V11. All V2-V11 attempts, only two consumed near exposures '
               'before the third adjustment. Reconstruct measured wall directions from the '
               'original pixels. Compare V10, V11, and V11 with one joint proposal only after '
               'all three observed directions fail the motion planner. The initial optical check '
               'also rejected the simple mean on V11. Include a fourth comparison using the '
               'existing physical blade bisector only after that shared orientation fails. '
               'Keep the original advance, '
               'centering, raw and early direction checks, clearance, IK and all six orientation '
               'tests. Keep successful V11 commands unchanged and leave any other failure intact. '
               'Seal before native sweeps using the exact fifth-row state at step 375. Compare '
               'start damage, alignment, clearance and exactly seven central rows. Report lateral '
               'offsets of plus and minus 0.05 mm. Require recovery of the no-guide refusal, '
               'no lost V11 plans and all proposed nominal sweeps exact, intact and aligned. '
               'No extrapolation to staged measurements, dynamic cutting or qualification.')


def predict_one(trial,slot,constants,settings):
    folder,files,d,station = load_slot(trial,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check('near' not in d.get('cycles',{}).get('2',{}),'missing pair')
        return {}
    cycle = d['cycles']['2']
    images = {}
    for k in KEYS:
        frame = cycle['images'][k]
        with patch.dict(replay.old.host.packet.VIEWS,work=sensor.window.VIEW):
            pixels = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for a in pixels:
            a.flags.writeable = False
        check(replay.old.optics.fingerprint(pixels)==d[k]['digest']==frame['result']['digest']
              and cycle['hold'][k]['timing']['functional'],'changed exposure')
        m = sensor.measure(pixels,constants)
        check(frame['result'].get('direction_wall',m)==m,'unreproduced wall')
        images[k] = dict(frame,result=dict(frame['result'],direction_wall=m))
    view = dict(cycles={'2':dict(images=images,approach=cycle['approach'])},
                observations=dict(settled=d['observations']['settled']),**{k:d[k] for k in KEYS})
    args = view,2,station,*settings,read(folder.parent/'registration.json')['binding']['settings']
    proposals,proofs = {},{}
    for key,fn in zip(MODES,(joint.live.ORIGINAL,joint.live.near,joint.near,joint.alternative),strict=True):
        try:
            p = fn(*args)
        except ValueError as exc:
            proposals[key] = dict(error=str(exc))
        else:
            check(p['digests']==[d[k]['digest'] for k in KEYS],'unbound placement')
            proofs[key] = p
            proposals[key] = dict(candidate=p['candidates'][-1],clearance_mm=p['min_clearance_mm'])
    baseline = 'early' if trial==TRIALS[-1] else 'original'
    check(proofs.get(baseline)==cycle.get('near'),'changed recorded plan')
    if 'early' in proofs:
        check(proofs.get('joint')==proofs['early'],'changed prior command')
    elif 'joint' in proofs:
        check(proposals['early']['error']=='no feasible shared blade direction' and
              proposals['joint']['candidate']['basis']=='joint','wrong fallback')
    if 'joint' in proofs:
        check(proofs.get('bisector')==proofs['joint'],'changed shared command')
    elif 'bisector' in proofs:
        check(proposals['joint']['error']=='no shared direction at third joint estimate'
              and proposals['bisector']['candidate']['bisector'],'unbound bisector')
    return proposals


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants,settings = first.archive.constants(),first.reach.constants()
    rows = {s+'/'+k:predict_one(s,k,constants,settings) for s in TRIALS for k in SLOTS}
    check(info==plan(),'changed proposal')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def network(folder,r,d):
    original = read(folder/'uncut.json')
    baseline = native.base.DamageBaseline(original)
    # Recover the exact measured row-five state from the central-loss-only native checkpoint.
    before = r['checkpoints']['visual_step_3_0']
    check(before['closures']==2 and before['edges']==dict(prefix_rows=5,farthest_row_end=5,
          farthest_partial_row_end=5,newly_dead_edges=10),'invalid starting edges')
    edges = np.asarray(original,dtype=int).reshape(-1,3).copy()
    for item in edges:
        a,b = sorted(item[:2])
        if a%24==11 and a//24<5 and b-a in (1,25):
            item[2] = 0
    check(native.exact(edges,5),'unrecoverable prior topology')
    if d['closures']==2:
        check(native.exact(read(folder/'final.json'),5),'wrong stationary network')
    return baseline,edges


def assess(folder,record,runtime,model):
    r,d = read(folder/'result.json'),read(folder/'run.json')
    baseline,edges = network(folder,r,d)
    step = d['third_confirm']['steps']
    check(step==375 and d['third_confirm']['consumed'],'wrong confirmation')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'][step-1],z['u'],z['v']
    result = {}
    for mode,item in record.items():
        if 'error' in item:
            result[mode] = dict(error=item['error'],passed=False,robust=0)
            continue
        proof = item['candidate']
        start,end = [model.pose(np.asarray(proof[k])) for k in ('start_q','hypothetical_q')]
        travel = chain.distance(start[:,3],end[:,3])
        check(.2<=travel<=2. and abs(travel-proof['travel_mm'])<1.e-8,'changed motion bound')
        first = native.sweep(runtime,model,start,xyz,edges)
        intact = np.array_equal(np.asarray(edges).ravel(),first)
        room = min(chain.clearance(model,end,x,v) for x in xyz[7,11:13])-.30
        origin = xyz[5,11:13].mean(0)
        aligned = all(chain.control.stage.alignment(model,p,origin,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
        trials = []
        for mm in OFFSETS:
            pose = end.copy()
            pose[:,3] += .001*mm*u
            cut = native.sweep(runtime,model,pose,xyz,edges)
            observed = native.describe(cut,baseline)
            trials.append(dict(observed,offset_mm=mm,exact=bool(native.exact(cut,7))))
        ok = bool(intact and trials[0]['exact'] and aligned and room>0.)
        result[mode] = dict(step=step,travel_mm=travel,intact=bool(intact),
                            aligned=bool(aligned),room_mm=room,tests=trials,passed=ok,
                            basis=proof['basis'],clearance_mm=item['clearance_mm'],
                            robust=sum(t['exact'] for t in trials[1:]) if ok else 0)
    return result


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TRIALS for k in SLOTS],'missing trial')
    cases = [r for r in rows.values() if r]
    check(all(list(c)==list(MODES) for c in cases),'missing placements')
    stats = {}
    for key in MODES:
        ready = [c[key] for c in cases if 'error' not in c[key]]
        for v in ready:
            check(v['step']==375 and .2<=v['travel_mm']<=2. and v['clearance_mm']>=.40
                  and [t['offset_mm'] for t in v['tests']]==list(OFFSETS) and all(
                  t['exact']==(t['lost']==14 and t['prefix']==t['farthest']==t['partial']==7
                  and not t['off_centre']) for t in v['tests']) and
                  v['passed']==bool(v['intact'] and v['aligned'] and v['room_mm']>0. and
                                   v['tests'][0]['exact']),'incorrect frozen grade')
        stats[key] = dict(ready=len(ready),passed=sum(r['passed'] for r in ready),
                          displaced=sum(r['robust'] for r in ready))
    check(all('error' in c['early'] or c['early']==c['joint'] for c in cases),'changed overlap')
    target = rows[TRIALS[-1]+'/'+SLOTS[-1]]
    check(all('error' in c['joint'] or c['bisector']==c['joint'] for c in cases),'changed shared pose')
    new = stats['bisector']
    recovered = target['bisector']['passed'] and target['bisector']['basis']=='joint'
    return dict(slots=len(rows),pairs=len(cases),modes=stats,recovered=recovered,
                passed=bool(recovered and new['passed']==new['ready']>stats['early']['ready']),
                new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed plans')
    runtime,model = old.stage.native.LuaRuntime(),first.reach.constants()[0]
    rows = {}
    with chdir(OUT):
        for key,item in read(OUT/'predictions.json').items():
            folder,files,_,_ = load_slot(*key.split('/'))
            if not item:
                rows[key] = {}
                continue
            check(all(sha(folder/name)==files[folder.name+'/'+name] for name in
                      ('result.json','support.npz','uncut.json','final.json')),'changed physical evidence')
            rows[key] = assess(folder,item,runtime,model)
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
