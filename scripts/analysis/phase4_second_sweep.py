"""Supplement the first closed reapproach audit, then check projected strokes on the cut network."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_second_approach as exp
from run_phase4_second_approach import HOME,ROOT,DATA,read,sha,check,emit,SLOTS,live
import phase4_second_approach_audit as previous
from phase4_second_approach_audit import old
import phase4_second_projection as control
import phase3_sequence_sweep as native

ID = 'phase4_second_projection_v1'
OUT = DATA/ID
BASE = HOME/exp.ID
PIN = '2475ffd94eda274afe0fc8c9fc5364055786827c0e7f5e32430cf31a56c93060'


def registration():
    folder = BASE/'continuation'
    proof = read(folder/'summary.json')
    check(sha(folder/'summary.json')==PIN and proof['lock']==sha(folder/'lock.json')
          and proof['physical']==sha(BASE/'lock.json') and proof['scores']==sha(folder/'scores.json')
          and proof['scorer']==sha(Path(previous.__file__))
          and proof==dict(previous.summarize(read(folder/'scores.json')),**{
              k:proof[k] for k in ('lock','physical','scores','scorer')})
          and proof['confirmed']==2 and proof['functional']==0 and not proof['passed'],
          'changed previous result')
    previous.replay.verify(exp,proof['lock'])
    files = [Path(__file__),Path(control.__file__),Path(previous.__file__),Path(previous.replay.__file__),
             Path(native.__file__),Path(native.initial.__file__),Path(old.stage.control.__file__),
             Path(control.stage.__file__),Path(live.path.__file__),native.initial.TISSUE]
    for k in ('registration','lock','outcomes','audit/lock','audit/start','continuation/start',
              'continuation/lock','continuation/scores','continuation/summary'):
        path = BASE/(k+'.json')
        check(sha(path)==sha(exp.OUT/path.relative_to(BASE)),'changed archive')
        files.append(path)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Keep all four original outcomes, including two refusals. The first audit used a legacy '
               'closed-only ninth return (park) to count the first eight accepted images. Check aligned '
               'at settled and separately require the actual post-bite retrace, park and second optical '
               'review plus the complete closed reapproach. Preserve all clocks and the first report. '
               'On every available new near pair independently project from each frame, using the original '
               'bisector, 0.10 mm setback, 3 mm maximum and no shortening. Lock before the sweep. '
               'Restore the real post-bite six lost edges and actual node positions separately at each '
               'frame. Require no additional damage at the start, exactly four new centre edges through '
               'row five at hypothetical closure, positive row-six room after 0.30 mm radius, alignment, '
               'limits and travel. Report both target errors below 0.05 mm separately and jointly. '
               'Known development histories only. No action, authority, new families or qualification.')


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    batch = read(BASE/'registration.json')
    records = read(exp.OUT/'continuation/predictions.json')
    model,limits,_ = old.reach.constants()
    rows = {}
    for name in SLOTS:
        log = read(exp.OUT/name/'run.json')
        item = log['continuation']
        rows[name] = None
        if not item.get('confirmed'):
            check(not item.get('issued') and not any(k in log for k in live.EXTENSION),'missing near image')
            continue
        frames = [records[name]['landmarks'][k] for k in live.EXTENSION]
        images = [log[k] for k in live.EXTENSION]
        try:
            result = control.project(item['plan'],frames,images,batch['station'],model,limits)
        except ValueError as exc:
            rows[name] = dict(projections=[],reason=str(exc))
        else:
            check(result['proof']==item['evidence'],'changed near optical proof')
            rows[name] = result
    check(plan==registration(),'changed optical inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',previous.replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def rechecked(data):
    # The legacy confirmed field becomes true only at the *uncut* park. It is never a cutting event.
    tags = old.stage.control.ORDER
    check(tags[-2:]==('settled','park') and list(data['observations'])==list(tags[:-1])
          and not data['confirmed'] and not data['functional'],'changed legacy stop')
    return bool(data['aligned'] and data['continuation']['confirmed'] and data['closures']==1
        and data['support']['steps']==265 and data['outcome']=='completed'
        and all(v['replay'] and v['accepted'] and v['accurate'] for v in data['observations'].values())
        and all(data['observations'][k]['prediction']['passed'] for k in old.stage.original.ADJUSTED)
        and all(data['observations'][k]['fixture']['tool'] and data['observations'][k]['angles']['admissible']
                for k in old.stage.original.CLOSE)
        and data['binding']['accepted'] and data['binding']['matched'] and data['binding']['negatives']==6
        and all(data[k]['passed'] for k in ('opening','arrival','stroke','bite','second'))
        and data['retraced']==3 and list(data['parked'])==['post','park']
        and all(v['passed'] for v in data['parked'].values())
        and list(data['hold'])==list(live.ORDER) and all(v['verified'] for v in data['hold'].values()))


def assess(runtime,model,axes,nodes,edges,base,row):
    start,end = [model.pose(np.asarray(row[k])) for k in ('start_q','hypothetical_q')]
    u,v = axes[:2]
    with chdir(OUT):
        unchanged = native.sweep(runtime,model,start,nodes,edges)
        cut = native.sweep(runtime,model,end,nodes,edges)
    check(native.exact(edges,3) and np.array_equal(np.asarray(edges).ravel(),unchanged),
          'unexpected damage at held position')
    change = native.describe(cut,base)
    origin = nodes[3,11:13].mean(0)
    fit = control.stage.alignment(model,end,origin,u,v)
    directions = old.stage.original.old.fixture.directions(model,end,u,v)
    room = min(live.path.clearance(model,end,p,v) for p in nodes[5,11:13])-.30
    travel = live.path.distance(end[:,3],start[:,3])
    check(travel==row['travel_mm'] and .2<=travel<=3. and row['closed_mm']==row['loss_mm']==0.,
          'unverified projected travel')
    ok = bool(native.exact(cut,5) and not change['off_centre'] and fit['admissible']
              and directions['tool'] and room>0. and (end[:,3]-start[:,3])@v>0.)
    return dict(change,intact=True,travel_mm=travel,room_mm=room,aligned=fit['admissible'],
                direction=directions['tool'],passed=ok)


def summarize(rows):
    check(list(rows)==SLOTS,'changed four-slot history')
    items = list(rows.values())
    frames = [x for row in items for x in row['projected']]
    check(all(len(row['projected']) in (0,2) and (not row['projected'] or row['approached'])
              and row['precise']==(len(row['errors_mm'])==2 and all(0.<=x<.05 for x in row['errors_mm']))
              for row in items),'incomplete projection or changed precision')
    check(all(v['intact'] and .2<=v['travel_mm']<=3. and (not v['passed'] or
              (v['room_mm']>0. and v['direction'] and v['aligned'] and not v['off_centre']
               and v['prefix']==v['farthest']==v['partial']==5 and v['lost']==10)) for v in frames),
              'invalid hypothetical topology')
    reached = sum(v['approached'] for v in items)
    exact = sum(v['passed'] for v in frames)
    joint = sum(v['approached'] and v['precise'] and len(v['projected'])==2
                and all(f['passed'] for f in v['projected']) for v in items)
    return dict(slots=len(rows),original_functional=0,closed_approach=reached,closed_passed=reached==4,
                projections=len(frames),exact=exact,precise_pairs=sum(v['precise'] for v in items),joint=joint,
                hypothetical_only=True,passed=joint==4,actual_second_bites=0,authority=False,
                qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==previous.replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed second projection')
    predicted = read(OUT/'predictions.json')
    audit = read(BASE/'continuation/scores.json')
    check(list(predicted)==list(audit)==SLOTS,'missing slot')
    model,_,_ = old.reach.constants()
    runtime = native.initial.LuaRuntime()
    rows = {}
    for name,record in predicted.items():
        grade = audit[name]
        targets = grade['targets']
        slot = rows[name] = dict(approached=rechecked(grade),error=grade['error'],errors_mm=[],
                                 precise=False,projected=[],reason=None)
        check(slot['approached']==bool(record),'unverified closed approach')
        if record is None:
            continue
        slot['errors_mm'] = [targets[k]['error_mm'] for k in live.EXTENSION]
        slot['precise'] = all(targets[k]['precise'] for k in live.EXTENSION)
        slot['reason'] = record.get('reason')
        folder = exp.OUT/name
        baseline = native.base.DamageBaseline(read(folder/'uncut.json'))
        edges = read(folder/'final.json')
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            axes = control.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
            nodes = z['nodes']
        for i,row in enumerate(record['projections']):
            slot['projected'].append(assess(runtime,model,axes,nodes[263+i],edges,baseline,row))
    report = summarize(rows)
    check(read(OUT/'start.json')==registration(),'changed scoring basis')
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
