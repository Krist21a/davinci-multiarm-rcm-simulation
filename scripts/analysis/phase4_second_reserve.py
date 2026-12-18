"""Second-stroke reserve. Freeze pre-move forecasts before judging translated vetoes and native cuts."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

import phase4_second_surface_replay as stage
from phase4_second_surface_replay import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,first,control,SHIFT,joint
import phase4_second_reserve_plan as policy
from phase4_second_reserve_plan import live,MODES,poses

ID = 'phase4_second_reserve_v1'
OUT = DATA/ID
GROUPS = {
    'phase4_visual_resume_v12':['resume','5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7'],
    'phase4_visual_resume_v13':['resume','ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d'],
    'phase4_visual_resume_v14':['resume','a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b'],
    'phase4_visual_resume_v15':['resume','defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e'],
    'phase4_visual_resume_v16':['resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'],
    'phase4_relax_probe_v6':['recovery','f4ff37db2abce07a2e4b5a8bb48eb4298d2f4ff0c4e029308ba30eb65ed11767'],
    'phase4_relax_probe_v7':['recovery','891b4ea9bb043b59f9d894cb6d528441c13d0b1f2f8970dd873acee5d275bf4e'],
    'phase4_relax_probe_v8':['recovery','5e7f1b82533bd6b6ccd0723f3c844e004974d3e2cccee3a0d550eb8cec50788b'],
    'phase4_relax_probe_v9':['recovery','621a0b6e4a31250cb8f682de6a8c65b39c0c7a71a9383f0df08bd847fe6e18c8'],
}
KEYS = [k+'/'+s for k in GROUPS for s in SLOTS]
lock = stage.replay.lock
native = joint.native


def plan():
    for group,(section,pin) in GROUPS.items():
        p = HOME/group/section
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p/'lock.json')==s['lock'] and sha(p.parent/'lock.json')==s['physical']
              and read(p.parent/'lock.json')['registration.json']==sha(p.parent/'registration.json'),
              'different optical rehearsal')
    fit = HOME/stage.ID/'fit.json'
    check(read(fit)['near']==policy.NEAR and read(fit)['staged']==live.FIT,'changed calibration')
    sources = [Path(m.__file__) for m in (stage,joint,policy,live,stage.dual,stage.dual.current,
               stage.dual.joint,stage.dual.path,control,native)]
    sources.extend([fit,Path(__file__),native.initial.TISSUE])
    return dict(id=ID,groups=GROUPS,methods=list(MODES),shifts=list(SHIFT),offsets=joint.OFFSETS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        design='Post hoc. All four slots from each of five recent full runs and four relax cohorts. '
               'Use only both near shots, the same calibration, original plan and encoders to choose. '
               'When both predict a failed corrected setback, compare first feasible quarter of '
               'the common raw-to-surface midpoint interval and the midpoint itself. Limit aim '
               'change to 0.15 mm. Re-solve both poses with the original interlocks. Keep the '
               'original on loss of support. Evaluate the two later optical vetoes with translated '
               'metal residuals and the original shifted-front controls. Then check native sweeps '
               'on the last closed snapshot for every placement, and actual arrivals if recorded. '
               'Require improved joint pass count, no lost joint successes, no added false accepts, '
               'exact central cuts with positive room, and report all lateral and axial offsets. '
               'No motion, live recovery, task completion or qualification.')


def predict_one(key,constants):
    f,files,d,station = stage.load_slot(*key.split('/'))
    if not all(d.get(k,{}).get('consumed') for k in stage.KEYS):
        check(d['closures']<2,'missing second approach')
        return {}
    model = constants[0]
    settings = read(f.parent/'registration.json')['binding']['settings']
    initial = d['observations']['settled']
    args = (initial,d['continuation']['plan'],[d['landmarks'][tag] for tag in control.NEAR],
            [d[tag] for tag in control.NEAR],station,*constants,settings)
    selection = policy.candidates(*args)
    base = selection['plans']['baseline']['proposal']
    check(base==d['adjustment']['proposal'],'different baseline plan')
    origin = poses(model,base['choice'])[0][:,3]
    obs = [control.reading(d,k,i,station,model) for i,k in enumerate(stage.KEYS)]
    ref = control.adjustment.reference.reference(initial,station)
    axes = control.consensus(obs)
    measures = [live.measurement(d['landmarks'][tag],o,station)
                for tag,o in zip(control.STAGED,obs[2:],strict=True)]
    views = []
    for tag,o in zip(stage.KEYS,obs,strict=True):
        check(sha(f/(tag+'.npz'))==files[f.name+'/'+tag+'.npz'] and d[tag]['digest']==o['digest'],
              'unbound optical source')
        views.append(o['digest'])
    plans = {}
    for mode,record in selection['plans'].items():
        proposal = record['proposal']
        p = proposal['choice']
        check(views[:2]==p['sources'][1:],'future observation in plan')
        a,b = poses(model,p)
        tests = [stage.votes(obs,measures,live.FIT,ref,axes,model,a,b,a[:,3]-origin,x) for x in SHIFT]
        plans[mode] = dict(candidate=p,retreat_mm=record['retreat_mm'],tests=tests)
    return dict(views=views,approach=selection['approach'],plans=plans)


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    constants = first.reach.constants()
    rows = {k:predict_one(k,constants) for k in KEYS}
    check(spec==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def sweep(model,runtime,start,end,xyz,u,v,edges):
    front = xyz[3,11:13].mean(0)
    pristine = np.array_equal(edges.ravel(),native.sweep(runtime,model,start,xyz,edges))
    aligned = all(joint.chain.control.stage.alignment(model,p,front,u,v)['admissible']
                  and joint.old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
    trials = []
    for du,dv in joint.OFFSETS:
        pose = end.copy()
        pose[:,3] += .001*(du*u+dv*v)
        cut = native.sweep(runtime,model,pose,xyz,edges)
        room = min(joint.chain.clearance(model,pose,point,v) for point in xyz[5,11:13])-.30
        trials.append(dict(exact=bool(native.exact(cut,5)),room_mm=float(room)))
    valid = [r['exact'] and r['room_mm']>0. for r in trials]
    return dict(intact=pristine,aligned=bool(aligned),trials=trials,robust=sum(valid[1:]),
                passed=bool(pristine and aligned and valid[0]))


def grade_one(key,case,runtime,model):
    if not case:
        return {}
    group,slot = key.split('/')
    f,files,d,station = stage.load_slot(group,slot)
    check(all(sha(f/file)==files[slot+'/'+file] for file in ('support.npz','result.json','uncut.json'))
          and d['staged_confirm']['steps']==281 and list(case['plans'])==list(MODES)
          and case['views']==[d[tag]['digest'] for tag in stage.KEYS],'changed placement')
    with np.load(f/'support.npz',allow_pickle=False) as z:
        nodes,u,v = z['nodes'],z['u'],z['v']
    result = read(f/'result.json')
    check(result['checkpoints']['visual_bite']['edges']==dict(prefix_rows=3,farthest_row_end=3,
          farthest_partial_row_end=3,newly_dead_edges=6),'changed first cut')
    edges = np.asarray(read(f/'uncut.json'),int).reshape(-1,3).copy()
    for e in edges:
        a,b = sorted(e[:2])
        if a%24==11 and a//24<3 and b-a in (1,25):
            e[2] = 0
    check(native.exact(edges,3),'changed base network')
    arrived = d['closures']>=2
    results = {}
    for mode,entry in case['plans'].items():
        p = entry['candidate']
        start,end = poses(model,p)
        tests = []
        check([x['shift'] for x in entry['tests']]==list(SHIFT)
              and p['sources'][1:]==case['views'][:2] and 0.<=entry['retreat_mm']<=.15
              and 0.<=p['closed_mm']<=.4 and .2<=p['travel_mm']<=2.
              and p['clearance_mm']>=.4,'changed segment')
        for t in entry['tests']:
            valid = all(control.adjustment.orientation(dict(axes=[u,v]),xyz[3,11:13].mean(0)
                        -.001*t['shift']*v,model,start,end)['ok'] for xyz in nodes[279:281])
            tests.append(dict(shift=t['shift'],accepted=t['dual'],valid=bool(valid)))
        frozen = sweep(model,runtime,start,end,nodes[280],u,v,edges)
        native_at_end = sweep(model,runtime,start,end,nodes[298],u,v,edges) if arrived else None
        passed = tests[0]['accepted'] and tests[0]['valid'] and frozen['passed'] and (
            not arrived or native_at_end['passed'])
        results[mode] = dict(tests=tests,frozen=frozen,arrival=native_at_end,joint=passed,
            retreat_mm=entry['retreat_mm'],travel_mm=p['travel_mm'],closed_mm=p['closed_mm'])
    check(case['plans']['baseline']['candidate']==d['adjustment']['proposal']['choice']
          and (not arrived or results['baseline']['tests'][0]['accepted']
          and results['baseline']['arrival']['trials'][0]['exact']),'original stroke not reproduced')
    return dict(arrived=arrived,approach=case['approach'],results=results)


def grade(raw):
    check(list(raw)==KEYS,'lost slots')
    model,runtime = first.reach.constants()[0],joint.old.stage.native.LuaRuntime()
    with chdir(OUT):
        return {k:grade_one(k,v,runtime,model) for k,v in raw.items()}


def summarize(rows):
    check(list(rows)==KEYS,'different cohorts')
    cases = [v for v in rows.values() if v]
    methods = {}
    for mode in MODES:
        pairs = [(c['results']['baseline'],c['results'][mode]) for c in cases]
        changes = [p for p in pairs if p[1]['retreat_mm']>0.]
        lost = sum(a['joint'] and not b['joint'] for a,b in pairs)
        gains = sum(b['joint'] and not a['joint'] for a,b in pairs)
        errors = sum(t['accepted'] and not t['valid'] for _,b in pairs for t in b['tests'])
        new = sum(t['accepted'] and not t['valid'] and not prior['accepted'] for a,b in pairs
                  for prior,t in zip(a['tests'],b['tests'],strict=True))
        unsafe = sum(not b['frozen']['passed'] or bool(b['arrival'] and not b['arrival']['passed'])
                     for _,b in changes)
        methods[mode] = dict(changed=len(changes),joint=sum(b['joint'] for a,b in pairs),gains=gains,
            losses=lost,false_accepts=errors,new_false_accepts=new,failed_sweeps_on_changes=unsafe,
            staged=sum(b['tests'][0]['accepted'] for a,b in pairs),
            frozen=sum(b['frozen']['passed'] for a,b in pairs),
            changed_offsets=sum(b['frozen']['robust'] for a,b in changes),
            eligible=bool(gains and not (lost or new or unsafe)))
    return dict(attempts=len(rows),staged=len(cases),arrived=sum(c['arrived'] for c in cases),
                methods=methods,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed second comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
