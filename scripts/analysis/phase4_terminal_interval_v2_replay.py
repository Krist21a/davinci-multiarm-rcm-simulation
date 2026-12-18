"""Compare alternative legal terminal allocations on frozen optical inputs, then on geometry."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_relative_cues_replay as prior
import phase4_terminal_allocation as allocation
import phase4_blade_span_replay as span
from phase4_relative_cues_replay import (ROOT,HOME,DATA,read,sha,emit,check,first,replay,SLOTS,
                                         TEST,chain,load_slot)
from phase4_blade_span_replay import native,old

ID = 'phase4_terminal_interval_v2'
OUT = DATA/ID
MODES = allocation.MODES
SHIFTS = ((0.,0.),(-.05,0.),(.05,0.),(0.,-.05),(0.,.05))


def registration():
    parent = HOME/'phase4_terminal_interval_v1'
    check(sha(parent/'summary.json')=='930e63ae350bb082335d950e10f79b701346d381aae7fdd6faf35c71b1ac93c2' and
          read(parent/'summary.json')['scores']==sha(parent/'scores.json'),'different split trial')
    group = HOME/prior.ID
    check(sha(group/'summary.json')=='42a6aa2ab1e9a0ad0d829c05aafddd1620393d5a5866606b4097d2efa3e2c2ee' and
          read(group/'start.json')==prior.registration(),'changed measurement comparison')
    files = [Path(m.__file__) for m in (allocation,allocation.budget,allocation.baseline,span,
             allocation.baseline.span,allocation.baseline.span.previous,chain.path,native,old)]
    return dict(id=ID,studies=TEST,slots=SLOTS,modes=list(MODES),shifts_mm=[list(x) for x in SHIFTS],
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in
                 [Path(__file__),*files,parent/'summary.json',native.initial.TISSUE,group/'summary.json']},
        design='Retrospective after V7 and the cue experiment. Every consumed fourth near pair from '
               'the 28 earlier attempts. Use current production candidate on two near photographs '
               'only. Preserve every accepted plan. Only on failure of the common closed pose after '
               'an equal split or joint fallback, sample from zero up to its original start share in '
               'steps of 1/32, recomputing every IK and optical constraint. Compare keeping start, '
               'lower median and greatest accepted fraction. Seal all plans before scoring the native '
               'frozen mesh at confirmation. Require an intact closed pose, geometry, alignment, '
               'positive final clearance, exactly 18 central bonds and no new losses. Among methods '
               'with all applicable positions correct and more than baseline, rank robustness to '
               'four axial or lateral displacements, then listed order. No inferred later image, '
               'permission to open, new completion or qualification.')


def predict_one(study,slot,constants):
    folder,_,d,station = load_slot(study,slot)
    keys = chain.tags(3)[:2]
    cycle = d['cycles'].get('3',{})
    if not all(d.get(k,{}).get('consumed') for k in keys):
        return {}
    check(d['fourth']['accepted'] and all(cycle['hold'][k]['timing']['functional']
          and d[k]['digest']==cycle['images'][k]['result']['digest'] for k in keys),'missing exposure')
    stripped = {k:d[k] for k in keys}
    stripped.update(cycles={'3':dict(approach=cycle['approach'],images={k:cycle['images'][k] for k in keys})},
                    observations=dict(settled=d['observations']['settled']),fourth=d['fourth'])
    settings = read(folder.parent/'registration.json')['binding']['settings']
    plans = allocation.inspect((stripped,3,station,*constants,settings))
    if study in TEST[-4:]:
        if 'near' in cycle:
            check(plans['baseline']['plan']==cycle['near'],'changed original placement')
        else:
            check(plans['baseline']['error']==read(HOME/study/'resume/summary.json')['stops'][slot],
                  'incorrect original refusal')
    return plans


def predict():
    info = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants = first.reach.constants()
    rows = {s+'/'+k:predict_one(s,k,constants) for s in TEST for k in SLOTS}
    check(info==registration(),'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,plans,model,runtime):
    if not plans:
        return {}
    folder,files,d,_ = load_slot(*key.split('/'))
    check(all(sha(folder/k)==files[folder.name+'/'+k] for k in ('result.json','uncut.json',
              'final.json','support.npz')),'changed structural evidence')
    base,edges = span.network(folder,read(folder/'result.json'),d)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'][d['fourth_confirm']['steps']-1],z['u'],z['v']
    origin = xyz[7,11:13].mean(0)
    def assess(r):
        if 'error' in r:
            return dict(r,passed=False)
        plan = r['plan']
        item = plan['candidates'][-1]
        a,b = [model.pose(np.array(item[k])) for k in ('start_q','hypothetical_q')]
        step = chain.distance(a[:,3],b[:,3])
        check(abs(item['travel_mm']-step)<1.e-8 and .2<=step<=min(2.,plan['budget']['limit_mm'])
              and item['closed_mm']<=.4 and item['clearance_mm']>=.4,'changed budget')
        aligned = all(chain.control.stage.alignment(model,p,origin,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (a,b))
        good = chain.control.stage.geometry(model,a,origin,u,v)
        intact = np.array_equal(edges.ravel(),native.sweep(runtime,model,a,xyz,edges))
        tests = []
        for du,dv in SHIFTS:
            pose = b.copy()
            pose[:,3] += .001*(du*u+dv*v)
            cut = native.sweep(runtime,model,pose,xyz,edges)
            room = min(chain.clearance(model,pose,x,v) for x in xyz[9,11:13])-.30
            tests.append(dict(native.describe(cut,base),offset=[du,dv],exact=bool(native.exact(cut,9)),
                              room_mm=room))
        passed = bool(intact and aligned and good['ok'] and tests[0]['exact'] and tests[0]['room_mm']>0.)
        return dict(fraction=r.get('fraction'),original=r.get('original'),budget=plan['budget'],travel_mm=step,geometry=good,
                    aligned=bool(aligned),intact=bool(intact),tests=tests,passed=passed)
    output = {}
    for mode,r in plans.items():
        # JSON deserialization does not retain object identity. Compare plans by content.
        if r==plans['baseline'] and mode!='baseline':
            output[mode] = output['baseline']
        else:
            output[mode] = assess(r)
    return output


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TEST for k in SLOTS],'missing state')
    cases = [r for r in rows.values() if r]
    stats = {k:dict(planned=0,passed=0,robust=0) for k in MODES}
    for case in cases:
        check(list(case)==list(MODES),'incomplete comparison')
        for mode,row in case.items():
            if 'error' not in case['baseline']:
                check(row==case['baseline'],'overwrote an accepted proposal')
            if 'error' in row:
                check(row['passed'] is False,'invalid acceptance')
                continue
            s = stats[mode]
            s['planned'] += 1
            s['passed'] += int(row['passed'])
            t = row['tests']
            check([a['offset'] for a in t]==[list(x) for x in SHIFTS] and all(
                a['exact']==(a['prefix']==a['partial']==a['farthest']==9 and a['lost']==18
                             and not a['off_centre']) for a in t) and
                row['passed']==bool(row['intact'] and row['aligned'] and row['geometry']['ok']
                   and t[0]['exact'] and t[0]['room_mm']>0.) and
                .2<=row['travel_mm']<=min(2.,row['budget']['limit_mm']),'invalid geometry')
            if row['passed']:
                s['robust'] += sum(a['exact'] and a['room_mm']>0. for a in t[1:])
    eligible = [m for m in MODES[1:] if stats[m]['passed']==len(cases)>stats['baseline']['passed']]
    chosen = max(eligible,key=lambda k:stats[k]['robust'],default=None)
    return dict(slots=len(rows),pairs=len(cases),stats=stats,chosen=chosen,passed=bool(chosen),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    model,runtime = first.reach.constants()[0],old.stage.native.LuaRuntime()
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
