"""Compare third-stroke joint proposals on original pre-adjustment pixels, then freeze and score."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_third_fit as fit
import phase4_third_wall as wall
import phase4_pair_heading_replay as heading
import phase4_cross_live as live
from phase4_pair_heading_replay import (HOME,DATA,ROOT,SLOTS,KEYS,read,sha,check,emit,lock,first,
                                         chain,centre,prior,OFFSETS,sensor,replay,load_slot)

ID = 'phase4_third_joint_v1'
OUT = DATA/ID
TRIALS = wall.STUDIES
SOURCE = HOME/wall.ID
PIN = '9a1cc3d4815cae8d0f2dabe550dde08a2a4587d4ae874579ae7e726727b207f5'
METHODS = ('registered',*fit.MODES)


def plan():
    s = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and s['scores']==sha(SOURCE/'scores.json') and
          read(SOURCE/'start.json')==wall.plan() and not any(
          v['eligible'] for v in s['methods'].values()),'changed preceding study')
    modules = (fit,wall,heading,live,live.paired,centre,prior,prior.native,prior.joint,chain,
               chain.control,chain.path,fit.path.stage.kinematics,sensor,replay)
    files = [Path(__file__),SOURCE/'summary.json',SOURCE/'scores.json',*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,slots=SLOTS,trials=TRIALS,methods=list(METHODS),offsets=list(OFFSETS),
        sources={**wall.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Retrospective V2 to V14, all slots. After V14, dry inspection of the four current '
               'optical near pairs. Require the V14 crossed-heading plan. Only the settled reference, '
               'parked pair and third near pair before movement are available. Compare the original '
               'registered centring preview with an intact and measured transverse midpoint, fixed '
               'or constrained orientation and full target or symmetric travel allocation capped at '
               '0.15 mm. No revised origin from an encoder. Preserve prior raw and corrected optical '
               'checks, original 2 mm maximum travel, 0.40 mm guards, all six pose comparisons and '
               'per-frame target checks. Lock all candidates before evaluating the original row-five '
               'state at step 375. Require unchanged coverage, all intact starts, alignment, exact '
               'nominal seven-row sweeps with positive room, lower worst optical start error, more '
               'correct displaced sweeps and more cases tolerating both lateral offsets, no loss of '
               'two-sided tolerance within any mount. Rank eligible modes by two-sided count, '
               'then total displaced count and smaller worst error. Report all negative results. '
               'These repeated fixtures do not provide independent validation. A new trial requires '
               'two fresh staged images and normal opening and travel vetoes. No control authority.')


def optical_inputs(name,slot,model,constants):
    folder,files,d,station = load_slot(name,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check('near' not in d.get('cycles',{}).get('2',{}),'incomplete third inputs')
        return None
    cycle = d['cycles']['2']
    images = {}
    for key in KEYS:
        frame = cycle['images'][key]
        with patch.dict(replay.old.host.packet.VIEWS,work=sensor.window.VIEW):
            pixels = replay.old.frame(folder,key,files[slot+'/'+key+'.npz'])
        for a in pixels:
            a.flags.writeable = False
        check(replay.old.optics.fingerprint(pixels)==d[key]['digest']==frame['result']['digest']
              and cycle['hold'][key]['timing']['functional'],'unverified optical record')
        m = sensor.measure(pixels,constants)
        check(frame['result'].get('direction_wall',m)==m,'changed wall evidence')
        images[key] = dict(frame,result=dict(frame['result'],direction_wall=m))
    history = dict(cycles={'2':dict(images=images,approach=cycle['approach'])},
                   observations=dict(settled=d['observations']['settled']),**{k:d[k] for k in KEYS})
    settings = read(folder.parent/'registration.json')['binding']['settings']
    return history,station,settings,cycle.get('near')


def evidence(history,station,model):
    c = history['cycles']['2']
    frames = [c['images'][k] for k in KEYS]
    obs = chain.path.pair(frames,[history[k] for k in KEYS],station,model,'near')
    ref = chain.adjustment.reference.reference(history['observations']['settled'],station)
    axis = chain.control.consensus(c['approach']['views']+list(obs))[0]
    pitch = np.mean([o['pitch'] for o in obs])
    return obs,ref,axis,pitch


def predict_one(name,slot,constants,params):
    model,limits,protocol = params
    inputs = optical_inputs(name,slot,model,constants)
    if inputs is None:
        return {}
    history,station,settings,real = inputs
    try:
        proof = live.near(history,2,station,*params,settings)
    except ValueError as exc:
        check(name not in TRIALS[-3:] or real is None,'different live refusal')
        return dict(refusal=str(exc))
    check(name not in TRIALS[-3:] or proof==real,'changed live plan')
    obs,ref,axis,pitch = evidence(history,station,model)
    candidate = proof['candidates'][-1]
    results = {}
    for method in METHODS:
        try:
            if method=='registered':
                cur = centre.preview(candidate,axis,pitch,obs,model,limits)
            else:
                cur = fit.fit(candidate,obs,ref,model,limits,settings,method)
            a,b = [np.asarray(cur[k]) for k in ('start_q','hypothetical_q')]
            verified = fit.margins(obs,ref,model,limits,a,b)
            check(abs(verified['travel_mm']-cur['travel_mm'])<1.e-8,'travel mismatch')
        except ValueError as exc:
            results[method] = dict(error=str(exc))
        else:
            results[method] = dict(candidate=cur,clearance_mm=verified['clearance_mm'],limits=verified)
    return dict(methods=results,sources=candidate['sources'])


def predict():
    info = plan()
    constants,params = first.archive.constants(),first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {n+'/'+k:predict_one(n,k,constants,params) for n in TRIALS for k in SLOTS}
    check(plan()==info,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(key,item,model,runtime):
    if 'methods' not in item:
        return item
    name,slot = key.split('/')
    folder,files,d,_ = load_slot(name,slot)
    check(all(sha(folder/k)==files[slot+'/'+k] for k in ('result.json','support.npz','uncut.json','final.json'))
          and item['sources'][1:]==[d[k]['digest'] for k in KEYS],'different trial evidence')
    result = prior.assess(folder,item['methods'],runtime,model)
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        mid = raw['nodes'][374,5,11:13].mean(0)
        u,v = raw['u'],raw['v']
    for m,r in result.items():
        if 'error' in r:
            continue
        proposal = item['methods'][m]
        c = proposal['candidate']
        a = model.pose(np.array(c['start_q']))
        actual = fit.path.stage.geometry(model,a,mid,u,v)
        r.update(optical=proposal['limits'],actual=actual,loss_mm=c['loss_mm'],
                 passed=bool(r['passed'] and actual['ok']))
    return dict(methods=result,sources=item['sources'])


def summary_entry(cases):
    valid = [r for r in cases.values() if 'error' not in r]
    for r in valid:
        check(r['step']==375 and .2<=r['travel_mm']<=2. and r['clearance_mm']>=.40 and
              [t['offset_mm'] for t in r['tests']]==list(OFFSETS) and
              all(t['exact']==(t['lost']==14 and t['prefix']==t['farthest']==t['partial']==7
                  and not t['off_centre']) for t in r['tests']) and
              r['robust']==(sum(t['exact'] for t in r['tests'][1:]) if r['intact'] and r['aligned']
                          and r['room_mm']>0. and r['tests'][0]['exact'] else 0)
              and r['passed']==bool(r['intact'] and r['aligned'] and r['room_mm']>0.
                  and r['tests'][0]['exact'] and r['actual']['ok']),'invalid sweep evidence')
    passed = [v for v in valid if v['passed']]
    return dict(ready=len(valid),passed=len(passed),exact=sum(v['tests'][0]['exact'] for v in valid),
                intact=sum(v['intact'] for v in valid),aligned=sum(v['aligned'] for v in valid),
                start_ok=sum(v['actual']['ok'] for v in valid),both=sum(v['robust']==2 for v in passed),
                displaced=sum(v['robust'] for v in passed),
                signed=[sum(v['tests'][i]['exact'] for v in passed) for i in (1,2)],
                worst_start_mm=max((v['optical']['worst_start_mm'] for v in valid),default=None),
                worst_actual_mm=max((v['actual']['error_mm'] for v in valid),default=None),
                min_room_mm=min((v['room_mm'] for v in valid),default=None),
                by_mount=[sum(v.get('passed',False) and v['robust']==2
                              for k,v in cases.items() if k.endswith('/'+s)) for s in SLOTS])


def eligible(s,base,n):
    return bool(n and s['passed']==base['passed']==n and s['worst_start_mm']<base['worst_start_mm']
                and s['both']>base['both'] and s['displaced']>base['displaced']
                and all(a>=b for a,b in zip(s['by_mount'],base['by_mount'],strict=True)))


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in TRIALS for s in SLOTS],'missing slot')
    pairs = {k:v for k,v in rows.items() if v}
    ready = {k:v['methods'] for k,v in pairs.items() if 'methods' in v}
    check(all(list(v)==list(METHODS) for v in ready.values()) and
          all('methods' in v or v['refusal'] for v in pairs.values()),'missing method')
    stats = {m:summary_entry({k:t[m] for k,t in ready.items()}) for m in METHODS}
    choices = [m for m in METHODS[1:] if eligible(stats[m],stats['registered'],len(ready))]
    pick = max(choices,key=lambda m:(stats[m]['both'],stats[m]['displaced'],-stats[m]['worst_start_mm']),
               default=None)
    return dict(slots=len(rows),pairs=len(pairs),available=len(ready),stats=stats,eligible=choices,
                selected=pick,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    model,runtime = first.reach.constants()[0],prior.old.stage.native.LuaRuntime()
    data = read(OUT/'predictions.json')
    with chdir(OUT):
        rows = {k:assess(k,v,model,runtime) for k,v in data.items()}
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
