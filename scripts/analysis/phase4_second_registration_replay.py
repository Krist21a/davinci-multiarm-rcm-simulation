"""Second-stroke factor comparison on retired runs. Seal every command before native scoring."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_second_registration as local
import phase4_current_surface_replay as prior
from phase4_current_surface_replay import ROOT,HOME,DATA,SLOTS,first,read,sha,emit,check,replay
from phase4_chain_audit import chain,old,native

ID = 'phase4_second_registration_v1'
OUT = DATA/ID
STUDIES = prior.STUDIES+['phase4_visual_resume_v4']
PINS = prior.PINS+('3247893cfa81a5305928b91e2387da205aa3e54cbe89ff8adff454b0b1782c57',)
KEYS = ('next_near','next_confirm')
OFFSETS = [[0.,0.],[-.05,0.],[.05,0.],[0.,-.05],[0.,.05]]


def registration():
    for study,pin in zip(STUDIES,PINS,strict=True):
        root = HOME/study
        folder = root/('resume' if 'resume' in study else 'chain')
        info = read(folder/'summary.json')
        check(sha(folder/'summary.json')==pin and info['physical']==sha(root/'lock.json')
              and info['scores']==sha(folder/'scores.json'),'changed study')
    paths = [Path(m.__file__) for m in (local,prior,local.current,local.path,local.path.stage,
             local.current.adjustment,local.current.control.policy,native,native.initial,replay)]
    return dict(id=ID,studies=STUDIES,pins=list(PINS),slots=SLOTS,modes=list(local.MODES),offsets_mm=OFFSETS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),*paths,native.initial.TISSUE]},
        design='Exploratory after identifying two repeated partial second closures. Include every retired '
               'trial from chain V7-10 and resume V2-4 with a measured second arrival. Compare original '
               'relative, absolute optical width, length and both planar coordinates. Re-solve both ends '
               'from the same two near observations under the unchanged 2 mm cap. Seal plans and refusals '
               'before replay on the frozen pre-closure mesh at step 299. Require baseline reproduction, '
               'no new damage at start, alignment, positive clearance and exactly ten central losses. '
               'Rank all-nominal passes by exact displaced endpoints at +/-0.05 mm per axis with clearance, '
               'then listed order. No choice on failure to improve nominal count. No later frame, motion '
               'or qualification credit. These are reuses of recorded optical estimates, not new images.')


def predict_one(study,slot,constants):
    folder,_,d,station = prior.load_slot(study,slot)
    if 'second_arrival' not in d:
        check(d['closures']<2,'missing second arrival')
        return {}
    check(d['second_arrival']['steps']==299 and d['second_arrival']['consumed'] and d['closures']>=2
          and d['second']['accepted'] and d['second']['verdict']['prefix']==3,'missing decision')
    settings = read(folder.parent/'registration.json')['binding']['settings']
    args = (d['observations']['settled'],d['continuation']['plan'],[d['landmarks'][k] for k in KEYS],
            [d[k] for k in KEYS],station,*constants,settings)
    result = {}
    for mode in local.MODES:
        def planner(*a):
            return local.propose(*a,mode)
        try:
            with patch.object(local.current,'proposal',planner):
                plan = local.current.closed(*args)
        except ValueError as exc:
            if mode=='original':
                raise
            result[mode] = dict(error=str(exc))
            continue
        if mode=='original':
            check(plan==d['adjustment']['proposal']==d['continuation']['evidence']
                  and plan['choice']['hypothetical_q']==d['reserve']['end_q'],'baseline mismatch')
        result[mode] = dict(candidate=plan['choice'],gap=plan['min_clearance_mm'])
    return result


def predict():
    plan = registration()
    constants = first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {study+'/'+slot:predict_one(study,slot,constants) for study in STUDIES for slot in SLOTS}
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def network(folder):
    slot = folder.name
    files = read(HOME/folder.parent.name/'lock.json')
    check(all(sha(folder/f)==files[slot+'/'+f] for f in ('support.npz','result.json','uncut.json')),
          'changed physics source')
    original = read(folder/'uncut.json')
    cp = read(folder/'result.json')['checkpoints']
    check(cp['visual_follow_1']['closures']==1 and cp['visual_follow_1']['edges']==dict(
          prefix_rows=3,farthest_row_end=3,farthest_partial_row_end=3,newly_dead_edges=6)
          and cp['visual_follow_2']['closures']==2,'invalid entry')
    edges = np.asarray(original,dtype=int).reshape(-1,3).copy()
    for edge in edges:
        a,b = sorted(edge[:2])
        if a%24==11 and a//24<3 and b-a in (1,25):
            edge[2] = 0
    check(native.exact(edges,3),'invalid initial network')
    return native.base.DamageBaseline(original),edges,cp['visual_follow_2']['edges']


def assess(folder,plans,runtime,model):
    baseline,edges,actual = network(folder)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'][298],z['u'],z['v']
    origin = xyz[3,11:13].mean(0)
    result = {}
    for mode,item in plans.items():
        if 'error' in item:
            result[mode] = dict(error=item['error'],passed=False,robust=0)
            continue
        p = item['candidate']
        start,end = [model.pose(np.asarray(p[k])) for k in ('start_q','hypothetical_q')]
        travel = chain.distance(start[:,3],end[:,3])
        check(abs(travel-p['travel_mm'])<1.e-8 and (end[:,3]-start[:,3])@v>0.,'changed advance')
        intact = np.array_equal(edges.ravel(),native.sweep(runtime,model,start,xyz,edges))
        aligned = all(chain.control.stage.alignment(model,pose,origin,u,v)['admissible'] and
                  old.stage.original.old.fixture.directions(model,pose,u,v)['tool'] for pose in (start,end))
        tests = []
        for du,dv in OFFSETS:
            pose = end.copy()
            pose[:,3] += .001*(du*u+dv*v)
            cut = native.sweep(runtime,model,pose,xyz,edges)
            room = min(chain.clearance(model,pose,x,v) for x in xyz[5,11:13])-.30
            tests.append(dict(native.describe(cut,baseline),offset=[du,dv],room_mm=room,
                              exact=bool(native.exact(cut,5))))
        ok = bool(intact and aligned and tests[0]['room_mm']>0. and tests[0]['exact'])
        result[mode] = dict(aligned=bool(aligned),intact=bool(intact),travel_mm=travel,closed_mm=p['closed_mm'],
                gap_mm=item['gap'],registration=p.get('registration'),tests=tests,passed=ok,
                robust=sum(t['exact'] and t['room_mm']>0. for t in tests[1:]) if ok else 0)
    return dict(actual=actual,results=result)


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in STUDIES for k in SLOTS],'missing slots')
    cases = [item for item in rows.values() if item]
    check(len(cases)==27,'missing second closure')
    for case in cases:
        check(list(case['results'])==list(local.MODES),'missing comparison')
        for mode,item in case['results'].items():
            if 'error' in item:
                check(mode!='original' and not item['passed'] and not item['robust'],'invalid refusal')
                continue
            reg = item['registration']
            tests = item['tests']
            base = tests[0]
            if mode=='original':
                check(reg is None and case['actual']==dict(prefix_rows=base['prefix'],
                      farthest_row_end=base['farthest'],farthest_partial_row_end=base['partial'],
                      newly_dead_edges=base['lost']),'baseline did not reproduce closure')
            else:
                check(reg['mode']==mode and np.linalg.norm(reg['correction_mm'])<=.400001 and
                      len(set(reg['sources']))==2,'invalid correction')
            check([t['offset'] for t in tests]==OFFSETS and all(t['exact']==(t['prefix']==t['partial']
                  ==t['farthest']==5 and t['lost']==10 and not t['off_centre']) for t in tests)
                  and .2<=item['travel_mm']<=2. and 0.<=item['closed_mm']<=.40 and item['gap_mm']>=.40
                  and item['passed']==bool(item['intact'] and item['aligned'] and base['exact']
                  and base['room_mm']>0.) and item['robust']==(sum(t['exact'] and t['room_mm']>0.
                  for t in tests[1:]) if item['passed'] else 0),'unverified score')
    ranks = {m:[sum(c['results'][m][k] for c in cases) for k in ('passed','robust')] for m in local.MODES}
    winner = max(ranks,key=ranks.get)
    passed = ranks[winner][0]==len(cases)>ranks['original'][0]
    return dict(slots=len(rows),applicable=len(cases),ranks=ranks,chosen=winner if passed else None,
                passed=passed,new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    model,runtime = first.reach.constants()[0],old.stage.native.LuaRuntime()
    with chdir(OUT):
        rows = {k:assess(DATA/k,v,runtime,model) if v else {} for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
