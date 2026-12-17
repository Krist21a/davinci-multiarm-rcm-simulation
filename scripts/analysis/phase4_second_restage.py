"""Repeat the bounded second-stroke test with full-span centring and a new closed start."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

import phase4_second_sweep as old
from phase4_second_sweep import old as review
from phase4_second_sweep import (HOME,ROOT,DATA,read,sha,check,emit,SLOTS,live,exp,previous,native)
import phase4_second_start as control

ID = 'phase4_second_restage_v1'
OUT = DATA/ID
BASE = HOME/old.ID
PIN = '0d279c69cb98e23d8c5e297b3c1a4f72dac71650c4d11c16c11a46720b2e7eac'
DESIGN = HOME/'phase4_visual_projection_v1'


def registration():
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==old.registration()
          and read(BASE/'lock.json')==previous.replay.lock(old.OUT)
          and proof==dict(old.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                          lock=sha(BASE/'lock.json')) and proof['exact']==0,'changed first comparison')
    source = read(DESIGN/'start.json')
    check(sha(DESIGN/'summary.json')=='172f5e9d39192de95b9ede5feff659cfa7edf8cc5a348967548adc76a2a5ab91'
          and read(DESIGN/'lock.json')['start']==sha(DESIGN/'start.json')
          and sha(DESIGN/'lock.json')==read(DESIGN/'summary.json')['lock']
          and all(sha(ROOT/k)==v for k,v in source['sources'].items())
          and source['settings']['3']==[4.75,.25],'different geometry reference')
    files = [Path(__file__),Path(old.__file__),Path(control.__file__),Path(control.kinematics.__file__),
             ROOT/'scripts/analysis/phase4_visual_projection.py',review.reach.DESIGN]
    for folder,keys in ((BASE,('start','lock','scores','summary')),(DESIGN,('start','lock','summary'))):
        files += [folder/(k+'.json') for k in keys]
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                settings=source['settings'],
                design='Known histories, exploratory paired comparison. Keep both stopped slots and all '
                       'four available images without substitution. Use the earlier optical projection '
                       'method with the existing measured pitch, tool-relative position, 4.75 degree setting, '
                       'half the entire visible and slit span to centre the blade, 0.10 mm setback, unshortened '
                       'goal and 2 mm second-stroke cap including solver margin. Require original two-frame '
                       'tests, start and end repeatability within 0.05 mm, closed adjustment <=0.40 mm, '
                       'minimum 0.40 mm clearance and genuine initial and final pose checks. Independently '
                       'verify the hypothetical held pose adds no damage and the subsequent static native '
                       'closure adds exactly four centre edges with the same row-six reserve. No actuator, '
                       'qualification, new families, retry or credit for a second stroke.')


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    station = read(old.BASE/'registration.json')['station']
    pred = read(exp.OUT/'continuation/predictions.json')
    model,limits,protocol = review.reach.constants()
    rows = {}
    for name in SLOTS:
        log = read(exp.OUT/name/'run.json')
        item = log['continuation']
        rows[name] = None
        if not item.get('confirmed'):
            check(not item.get('issued'),'missing near image')
            continue
        frames = [pred[name]['landmarks'][k] for k in live.EXTENSION]
        images = [log[k] for k in live.EXTENSION]
        try:
            result = control.project(item['plan'],frames,images,station,model,limits,protocol,plan['settings'])
        except ValueError as exc:
            rows[name] = dict(projections=[],reason=str(exc))
        else:
            check(result['proof']==item['evidence'],'changed input')
            rows[name] = result
    check(plan==registration(),'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',previous.replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(runtime,model,axes,nodes,edges,base,row):
    u,v = axes[:2]
    start,end = [model.pose(np.asarray(row[k])) for k in ('start_q','hypothetical_q')]
    origin = nodes[3,11:13].mean(0)
    with chdir(OUT):
        initial = native.sweep(runtime,model,start,nodes,edges)
        cut = native.sweep(runtime,model,end,nodes,edges)
    check(native.exact(edges,3),'unverified first cut')
    intact = bool(np.array_equal(np.asarray(edges).ravel(),initial))
    change = native.describe(cut,base)
    aligned = all(control.stage.alignment(model,p,origin,u,v)['admissible'] for p in (start,end))
    direction = all(review.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
    ready = control.stage.geometry(model,start,origin,u,v)['ok']
    room = min(live.path.clearance(model,end,p,v) for p in nodes[5,11:13])-.30
    travel = live.path.distance(end[:,3],start[:,3])
    check(travel==row['travel_mm'] and .2<=travel<=2. and row['closed_mm']<=.4 and row['loss_mm']==0.
          and row['clearance_mm']>=.4 and (end[:,3]-start[:,3])@v>0.,'changed second motion')
    exact = native.exact(cut,5)
    ok = bool(intact and ready and exact and not change['off_centre'] and aligned and direction and room>0.)
    return dict(change,intact=intact,ready=bool(ready),exact=exact,travel_mm=travel,closed_mm=row['closed_mm'],
                shift_mm=row['shift_mm'],room_mm=room,aligned=aligned,direction=direction,passed=ok)


def summarize(rows):
    check(list(rows)==SLOTS,'incomplete series')
    prior = read(BASE/'scores.json')
    for n,row in rows.items():
        check(all(prior[n][k]==row[k] for k in ('approached','errors_mm','precise','error'))
              and len(row['projected']) in (0,2) and (row['approached'] or not row['projected']),
              'changed paired coverage')
    frames = [v for group in rows.values() for v in group['projected']]
    check(all(.2<=v['travel_mm']<=2. and v['closed_mm']<=.4
              and v['exact']==(v['prefix']==v['partial']==v['farthest']==5 and v['lost']==10 and not v['off_centre'])
              and v['passed']==bool(v['intact'] and v['ready'] and v['exact'] and v['aligned']
                                     and v['direction'] and v['room_mm']>0.) for v in frames),'invalid projection')
    joint = sum(bool(row['precise'] and len(row['projected'])==2 and all(v['passed'] for v in row['projected']))
                for row in rows.values())
    return dict(slots=len(rows),projections=len(frames),exact=sum(v['exact'] for v in frames),
                verified=sum(v['passed'] for v in frames),joint=joint,passed=joint==4,
                source_stops=sum(not row['approached'] for row in rows.values()),
                off_centre=sum(bool(v['off_centre']) for v in frames),
                hypothetical_only=True,actual_second_bites=0,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==previous.replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'unverified projections')
    predicted = read(OUT/'predictions.json')
    rows = read(BASE/'scores.json')
    check(list(predicted)==list(rows)==SLOTS,'missing slot')
    model,_,_ = review.reach.constants()
    runtime = native.initial.LuaRuntime()
    for name,row in rows.items():
        record = predicted[name]
        check(row['approached']==bool(record),'unexpected candidate')
        if not record:
            continue
        row.update(projected=[],reason=record.get('reason'))
        folder = exp.OUT/name
        baseline = native.base.DamageBaseline(read(folder/'uncut.json'))
        edges = read(folder/'final.json')
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            axes = control.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
            nodes = z['nodes']
        for i,target in enumerate(record['projections']):
            row['projected'].append(assess(runtime,model,axes,nodes[263+i],edges,baseline,target))
    report = summarize(rows)
    check(read(OUT/'start.json')==registration(),'changed basis')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction digest')
        score(sys.argv[2])
