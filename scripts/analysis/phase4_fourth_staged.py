"""Compare fourth approach allocations and the two actual post-move vetoes without acting."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_terminal_interval_v2_replay as old
from phase4_terminal_interval_v2_replay import ROOT,HOME,DATA,read,sha,check,emit,first,SLOTS,native
from phase4_chain_replay import lock
import phase4_resume_surface as sensor
import phase4_adaptive_terminal as live

ID = 'phase4_fourth_staged_v1'
OUT = DATA/ID
PINS = {'phase4_visual_resume_v14':'e5d031616fef62885a724333ebc3549b974b9a31ac55c6b7fe604d2d5f28bd71',
        'phase4_visual_resume_v15':'04b54dd628dbee324245189442715dda062471ded86302951034bf3cd5c4a3d5'}
a = sensor.a


def plan():
    modules = (sensor,sensor.dual,sensor.dual.optical,a,a.adjustment,a.path,live,live.allocation,
               old,old.span,native,native.initial)
    files = [Path(__file__),native.initial.TISSUE,*(Path(m.__file__) for m in modules),
             *(ROOT/'config/task'/(n+'.json') for n in PINS)]
    return dict(id=ID,raw=PINS,slots=SLOTS,methods=list(old.MODES),offsets=list(map(list,old.SHIFTS)),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='After observing the last V15 refusal, account for every V14/V15 slot. Reconstruct '
               'the four existing terminal plans from the two pre-move views, compare the actual '
               'command to the preselected furthest mode, and decompose both actual stationary '
               'shutters into wall/face, metal/kinematic and intact/observed orientation checks. '
               'No imagined images at other poses. Lock before native replay. Score all plans on the '
               'pre-move snapshot and the actual one at both post-move instants. At 495 sweep the '
               'actual endpoint at nominal and four original displacements. No new command, movement '
               'credit, qualification or changes to an issued refusal.')


def load_slot(name,slot):
    base = DATA/name
    check(sha(base/'lock.json')==PINS[name] and slot in SLOTS,'different raw seal')
    files = read(base/'lock.json')
    folder = base/slot
    check(sha(folder/'run.json')==files[slot+'/run.json']
          and sha(base/'registration.json')==files['registration.json'],'changed capture')
    return folder,files,read(folder/'run.json'),read(base/'registration.json')['station']


def staged(d,station,model):
    cycle = d['cycles']['3']
    keys = a.tags(3)[:4]
    frames,rows = [cycle['images'][k] for k in keys],[d[k] for k in keys]
    obs = [o for i in (0,2) for o in a.path.pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ref = a.adjustment.reference.reference(d['observations']['settled'],station)
    axes,_ = a.live.estimate(cycle['approach'],obs,ref)
    candidate = cycle['near']['candidates'][-1]
    start,end = [model.pose(a.geo.array(candidate[k],(6,))) for k in ('start_q','hypothetical_q')]
    result,measurements = [],[]
    for f,o,r in zip(frames[2:],obs[2:],rows[2:],strict=True):
        m = sensor.measurement(f,o,station)
        measurements.append(m)
        rev = sensor.dual.optical.correct(o,m,sensor.sensor.METAL_MM,start[:,3])
        seen = start.copy()
        seen[:,3] = rev['tip']
        cases = {}
        for label,front in [('wall',o['front']),('face',rev['front'])]:
            for who,p in [('metal',seen),('pose',start)]:
                gap = a.path.clearance(model,p,front,o['v'])
                values = [a.adjustment.orientation(dict(axes=frame),front,model,p,end)
                          for frame in (ref['axes'],axes)]
                cases[label+'_'+who] = dict(gap_mm=gap,errors_mm=[v['start']['error_mm'] for v in values],
                    angles=all(q['admissible'] for v in values for q in v['angles']),
                    ok=bool(gap>=.40 and all(v['ok'] for v in values)))
        result.append(dict(step=r['steps'],digest=o['digest'],checks=cases))
    try:
        sensor.dual.check_pair(obs,measurements,sensor.sensor.METAL_MM,model,start,end,ref,axes)
    except ValueError as exc:
        check(str(exc)=='inconsistent current wall or surface geometry','unexpected refusal')
        permitted = False
    else:
        permitted = True
    check(permitted==('proof' in cycle),'different live veto')
    return dict(frames=result,permitted=permitted,budget=cycle['near']['budget'])


def predict():
    info = plan()
    constants = first.reach.constants()
    rows = {}
    with patch.object(old,'load_slot',load_slot):
        for name in PINS:
            for slot in SLOTS:
                folder,_,d,station = load_slot(name,slot)
                key = name+'/'+slot
                proposals = old.predict_one(name,slot,constants)
                if not proposals:
                    check('fourth_stage' not in d,'omitted command')
                    rows[key] = {}
                    continue
                settings = read(folder.parent/'registration.json')['binding']['settings']
                actual = live.near(d,3,station,*constants,settings)
                check(actual==d['cycles']['3']['near'] and actual['candidates']==proposals['furthest']['plan']['candidates'],
                      'unmatched fourth approach')
                rows[key] = dict(proposals=proposals,observed=staged(d,station,constants[0]))
    check(plan()==info,'changed protocol')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(key,row,model,runtime):
    if not row:
        return {}
    pre = old.grade(key,row['proposals'],model,runtime)
    folder,files,d,_ = load_slot(*key.split('/'))
    result = read(folder/'result.json')
    base,edges = old.span.network(folder,result,d)
    case = row['proposals']['furthest']['plan']['candidates'][-1]
    start,end = [model.pose(np.asarray(case[k])) for k in ('start_q','hypothetical_q')]
    observed = row['observed']
    check(d['closures']==3+int(observed['permitted']),'different opening history')
    shots = []
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes,u,v = z['nodes'],z['u'],z['v']
    for f in observed['frames']:
        i = f['step']-1
        xyz = nodes[i]
        check(len(nodes)==len(result['monitor']) and result['monitor'][i]['closures']==3,'different state')
        centre = xyz[7,11:13].mean(axis=0)
        actual = a.adjustment.orientation(dict(axes=[u,v]),centre,model,start,end)
        intact = np.array_equal(edges.ravel(),native.sweep(runtime,model,start,xyz,edges))
        tests = []
        for du,dv in old.SHIFTS if i==494 else old.SHIFTS[:1]:
            pose = end.copy()
            pose[:,3] += .001*(du*u+dv*v)
            cut = native.sweep(runtime,model,pose,xyz,edges)
            room = min(a.path.clearance(model,pose,x,v) for x in xyz[9,11:13])-.30
            tests.append(dict(native.describe(cut,base),offset=[du,dv],exact=bool(native.exact(cut,9)),
                              room_mm=room))
        shots.append(dict(step=i+1,intact=bool(intact),geometry=actual,tests=tests))
    return dict(observed=observed,pre=pre,shots=shots)


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'missing placement')
    ready = {k:v for k,v in rows.items() if v}
    with patch.object(old,'TEST',list(PINS)):
        pre = old.summarize({k:r.get('pre',{}) for k,r in rows.items()})
    totals = dict(allowed=0,allocated=0,intact=0,geometry=0,exact=0,displaced=0)
    failures = {}
    for k,v in ready.items():
        o = v['observed']
        check([f['step'] for f in o['frames']]==[494,495]==[f['step'] for f in v['shots']]
              and len({f['digest'] for f in o['frames']})==2,'different staging pair')
        bad = []
        for f,s in zip(o['frames'],v['shots'],strict=True):
            check(list(f['checks'])==['wall_metal','wall_pose','face_metal','face_pose'],'missing veto')
            for method,test in f['checks'].items():
                if not test['ok']:
                    bad.append([f['step'],method])
            check([t['offset'] for t in s['tests']]==list(map(list,old.SHIFTS if f['step']==495 else old.SHIFTS[:1]))
                  and all(t['exact']==(t['lost']==18 and t['prefix']==t['farthest']==t['partial']==9
                          and not t['off_centre']) for t in s['tests']),'inconsistent replay')
            totals['intact'] += int(s['intact'])
            totals['geometry'] += int(s['geometry']['ok'])
            totals['exact'] += int(s['tests'][0]['exact'])
            totals['displaced'] += sum(t['exact'] for t in s['tests'][1:])
        check(o['permitted']==(not bad),'wrong refusal')
        if bad:
            failures[k] = bad
        totals['allowed'] += int(o['permitted'])
        totals['allocated'] += int(o['budget']['mode']=='allocated')
    return dict(slots=len(rows),pairs=len(ready),pre_move=pre['stats'],post_move=totals,
                failed_checks=failures,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed input')
    model,runtime = first.reach.constants()[0],old.old.stage.native.LuaRuntime()
    with chdir(OUT),patch.object(old,'load_slot',load_slot):
        rows = {k:assess(k,v,model,runtime) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected placement seal')
        score(sys.argv[2])
