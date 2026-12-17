"""Functional replay of the same second stroke from every available pair. No motion interface."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

import phase4_adjustment_stops as stops
from phase4_adjustment_stops import HOME,ROOT,DATA,SLOTS,read,sha,emit,check,exp,live,bounded,stage
from phase4_second_approach import reading,clearance,geo,distance
from phase4_second_restage import native,review,previous

ID = 'phase4_second_outcome_v1'
OUT = DATA/ID
GROUPS = (exp.base,exp)
NAMES = [g.ID+'/'+n for g in GROUPS for n in SLOTS]
TAGS = (('post','park'),exp.base.live.EXTENSION,live.TAGS)
PHASES = ('remote','near','held')


def registration():
    proof = stops.registration()
    files = [Path(x.__file__) for x in (stops,live,live.path,bounded,stage,native,native.initial,
                                        bounded.kinematics,previous.replay)]
    files += [native.initial.TISSUE,Path(__file__),HOME/stops.ID/'summary.json']
    check(sha(files[-1])=='f59e89305dc1f1a44f68e695bba394dcf83594006ba112ded50fe9c6b73bfc0a','different stop analysis')
    for g in GROUPS:
        folder = HOME/g.ID
        r = read(folder/'continuation/summary.json')
        check(r['lock']==sha(folder/'continuation/lock.json') and r['physical']==sha(folder/'lock.json')
              and r['scores']==sha(folder/'continuation/scores.json'),'changed cohort')
        files.extend(folder/p for p in ('lock.json','continuation/summary.json','continuation/scores.json'))
    return dict(id=ID,inputs=proof['inputs'],files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                histories=NAMES,design='Functional development replay. Keep all eight original stops. '
                'Each of two parked exposures independently supplies a direct closed start and second '
                'stroke via tool-relative displacement and original full-span centring. Repeat on every '
                'available near pair. At the actual adjusted pose test only the already bound endpoint. '
                'No per-image selection. Require intact start, exactly four added centre edges through row '
                'five, reserve at row six, independent direction, clearance and travel checks on BOTH frames. '
                'Retain all 0.05 mm errors, original stops and timing as diagnostics. Require all eight '
                'parked pairs for full direct feasibility. Static screen only, no actuation, motion credit, '
                'dynamic retention claim, gate change, retry or qualification.')


def project(view,row,station,constants,settings):
    model,limits,protocol = constants
    R,t = exp.sensor.validate_camera(station)
    obs = reading(view,row,R,t,model)
    if view['result']['chart']['state']=='near':
        return bounded.single(view,row,station,*constants,settings)
    q,u,v = (obs[k] for k in ('q','u','v'))
    tip = model.pose(q)[:,3]
    front = tip+(obs['front']-obs['tip'])
    aim = tip+(obs['target']-obs['tip'])
    check(view['result']['chart']['state']=='remote' and .004<(front-tip)@v<.013 and
          protocol['max_advance_mm']==[3,2,2,2] and protocol['aim_before_diagonal_mm']==.10
          and settings['3']==[4.75,.25],'wrong optical stage')
    c,s = np.cos(np.deg2rad(4.75)),np.sin(np.deg2rad(4.75))
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(.009<line@v,'backward blade')
    shift = .0005*(4.5*obs['pitch']-.10)*float(line@u)/float(line@v)
    a,b,loss = bounded.segment(front,v,aim+shift*u,.002)
    start = bounded.kinematics.solve(model,limits,q,a,x,z)
    end = bounded.kinematics.solve(model,limits,start,b,x,z)
    held,goal = model.pose(start),model.pose(end)
    arc = np.linspace(q,start,16)
    gap = min(clearance(model,model.pose(j),obs['front'],v) for j in arc)
    travel = distance(goal[:,3],held[:,3])
    closed = distance(held[:,3],tip)
    check(loss==0. and 0.<closed<13. and gap>=.4 and .2<=travel<=2. and (goal[:,3]-held[:,3])@v>0.
          and all(geo.in_limits(j,limits,3.) for j in arc)
          and stage.geometry(model,held,front,u,v)['ok']
          and all(stage.alignment(model,p,front,u,v)['admissible'] for p in (held,goal)),
          'no direct path')
    return dict(start_q=start.tolist(),hypothetical_q=end.tolist(),closed_mm=closed,travel_mm=travel,
                clearance_mm=gap,loss_mm=loss,digest=row['digest'])


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    constants = exp.first.reach.constants()
    settings = read(HOME/exp.ID/'registration.json')['binding']['settings']
    for g in GROUPS:
        audit = previous if g==exp.base else stops.audit
        batch,_,views = audit.replay.verify(g,read(HOME/g.ID/'continuation/summary.json')['lock'])
        for name in SLOTS:
            log = read(g.OUT/name/'run.json')
            frames = views[name]['landmarks']
            result = records[g.ID+'/'+name] = {}
            check(list(frames)==[k for pair in TAGS[:len(frames)//2] for k in pair]
                  and len(frames) in (2,4,6),'unexpected exposures')
            for phase,tags in zip(PHASES,TAGS,strict=True):
                if tags[0] not in frames:
                    continue
                items = result[phase] = []
                for key in tags:
                    row,frame = log[key],frames[key]
                    check(row['consumed'] and row['digest']==frame['result']['digest'],'unbound frame')
                    if phase=='held':
                        proposal = log['adjustment']['proposal']
                        check(log['adjustment']['issued'] and np.allclose(row['q'],live.gate.command(proposal),
                              atol=1.e-6,rtol=0.),'wrong held start')
                        candidate = dict(proposal['projections'][-1],held_digest=row['digest'])
                    else:
                        try:
                            candidate = project(frame,row,batch['station'],constants,settings)
                        except ValueError as exc:
                            candidate = dict(refusal=str(exc))
                    items.append(candidate)
    check(registration()==plan,'changed projection source')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',previous.replay.lock(OUT))
    print(sha(OUT/'lock.json'),flush=True)


def score_pose(runtime,model,axes,nodes,edges,base,p):
    if 'refusal' in p:
        return dict(p,passed=False)
    start,end = [model.pose(np.asarray(p[k])) for k in ('start_q','hypothetical_q')]
    u,v = axes[:2]
    centre = nodes[3,11:13].mean(0)
    with chdir(OUT):
        prior = native.sweep(runtime,model,start,nodes,edges)
        cut = native.sweep(runtime,model,end,nodes,edges)
    intact = bool(np.array_equal(np.asarray(edges).ravel(),prior))
    aligned = all(stage.alignment(model,pose,centre,u,v)['admissible'] and
                  review.stage.original.old.fixture.directions(model,pose,u,v)['tool'] for pose in (start,end))
    exact = native.exact(cut,5)
    room = min(clearance(model,end,n,v) for n in nodes[5,11:13])-.30
    ready = stage.geometry(model,start,centre,u,v)['ok']
    travel = distance(start[:,3],end[:,3])
    check(travel==p['travel_mm'] and .2<=travel<=2. and p['loss_mm']==0. and p['clearance_mm']>=.40
          and (end[:,3]-start[:,3])@v>0.,'changed stroke')
    return dict(native.describe(cut,base),intact=intact,exact=bool(exact),aligned=bool(aligned),
                ready=bool(ready),room_mm=room,travel_mm=travel,closed_mm=p['closed_mm'],
                passed=bool(intact and ready and exact and aligned and room>0.))


def summarize(rows):
    check(list(rows)==NAMES,'incomplete cohort')
    groups = {}
    for phase,total in zip(PHASES,(8,5,1),strict=True):
        pairs = [r[phase] for r in rows.values() if phase in r]
        check(len(pairs)==total and all(len(p)==2 for p in pairs),'missing pairs')
        tests = [v for pair in pairs for v in pair]
        for v in tests:
            if 'refusal' in v:
                check(v['refusal'] and not v['passed'],'unrecorded refusal')
                continue
            check(v['exact']==(v['lost']==10 and not v['off_centre'] and
                  v['prefix']==v['partial']==v['farthest']==5)
                  and v['passed']==bool(v['intact'] and v['exact'] and v['ready'] and v['aligned']
                                        and v['room_mm']>0. and .2<=v['travel_mm']<=2.),
                  'invalid static credit')
        groups[phase] = dict(pairs=total,frames=len(tests),solved=sum('refusal' not in v for v in tests),
            exact=sum(bool(v.get('exact')) for v in tests),off_centre=sum(bool(v.get('off_centre')) for v in tests),
            verified=sum(v['passed'] for v in tests),both=sum(all(v['passed'] for v in p) for p in pairs))
    return dict(groups=groups,direct_feasible=groups['remote']['both']==8,static_only=True,
                actual_second_bites=0,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==previous.replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'unlocked candidates')
    rows = {}
    runtime = native.initial.LuaRuntime()
    model = exp.first.reach.constants()[0]
    for name,pairs in read(OUT/'predictions.json').items():
        group,slot = name.split('/')
        folder = DATA/name
        locked = read(HOME/group/'lock.json')
        for k in ('uncut.json','final.json','support.npz'):
            check(locked[slot+'/'+k]==sha(folder/k),'changed physical packet')
        old = read(HOME/group/'continuation/scores.json')[slot]
        check(old['bite']['passed'] and old['second']['passed']
              and all(v['verified'] for v in old['hold'].values()),'missing first stroke or support')
        edges = read(folder/'final.json')
        check(native.exact(edges,3),'unverified first bite')
        base = native.base.DamageBaseline(read(folder/'uncut.json'))
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            axes = geo.orthogonal([f['u'],f['v'],np.cross(f['u'],f['v'])])
            nodes = f['nodes']
        row = rows[name] = dict(original_stop=old['error'],original_errors_mm=[v['error_mm']
                                 for v in old['targets'].values()])
        for phase,items in pairs.items():
            index = {'remote':247,'near':263,'held':279}[phase]
            row[phase] = [score_pose(runtime,model,axes,nodes[index+i],edges,base,v)
                          for i,v in enumerate(items)]
    report = summarize(rows)
    check(registration()==read(OUT/'start.json'),'changed scoring source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected locked candidates')
        score(sys.argv[2])
