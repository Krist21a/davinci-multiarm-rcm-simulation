"""Audit native trajectories after locking. Score proposed strokes only on stationary copies."""
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_bisector_audit as old
from phase4_near_stage_audit import (read,sha,emit,check,reach,archive,shutter,window,host,optics,
                                     SLOTS,verify,mechanics,geo,prior,geometry)
from phase4_first_stage import Sequence,ORDER,STEPS,CLOSE,MOVES,ADJUSTED,alignment
import phase4_first_observer as eye
import phase3_first_sweep as native


def projection(runtime,folder,tag,row,model,actual,frame,xyz):
    item = row['decision']['projection']
    start = model.pose(geo.array(item['start_q'],(6,)))
    end = model.pose(geo.array(item['hypothetical_q'],(6,)))
    held = geo.array(actual,(3,4))
    if tag in ADJUSTED:
        check(np.array_equal(item['start_q'],row['q']) and item['closed_mm']==0.,
              'missed current encoder position')
    origin = xyz[0,11:13].mean(0)
    u,v = frame[:2]
    original = read(folder/'uncut.json')
    with chdir(folder.parent):
        intact = bool(np.array_equal(native.sweep(runtime,model,held,xyz,original),np.asarray(original).ravel()))
        _,loss = native.evaluate(runtime,model,end,xyz,original,u,v)
    fit = alignment(model,end,origin,u,v)
    direction = old.fixture.directions(model,end,u,v)
    room = min(old.control.previous.clearance(model,end,p,v) for p in xyz[3,11:13])-.3
    nominal = float(1000.*np.linalg.norm(end[:,3]-start[:,3]))
    travel = float(1000.*np.linalg.norm(end[:,3]-held[:,3]))
    check(abs(nominal-item['travel_mm'])<=1.e-9 and nominal<=3. and 0.<=item['loss_mm']<=.15,
          'unverified stroke budget')
    good = (intact and loss['exact_three'] and not loss['off_centre'] and fit['admissible']
            and direction['tool'] and room>0. and .2<=travel<=3. and (end[:,3]-held[:,3])@v>0.)
    return dict(loss,intact=intact,alignment=fit,fixture=direction,room_mm=room,held_travel_mm=travel,
                planned_mm=nominal,closed_mm=item['closed_mm'],loss_mm=item['loss_mm'],passed=bool(good))


def motions(moves,commands,ready,confirmed):
    """A decision that failed to complete must never appear as a later movement."""
    allowed = commands+([ready] if confirmed else [])
    check(len(moves)<=len(allowed) and len(allowed)<=5,'unconfirmed move')
    for i,move in enumerate(moves):
        check(move['closed'] and (i==len(moves)-1 or move['accepted'])
              and np.allclose(move['q'],allowed[i],rtol=0.,atol=1.e-6 if i==4 else 0.),
              'unbound or repeated motion')
    return len(moves)==5 and confirmed and all(m['accepted'] for m in moves)


def audit(folder,batch,camera,runtime):
    log,r = (read(folder/(f+'.json')) for f in ('run','result'))
    stats,nodes,frame = mechanics(folder,log,r,batch)
    observed = log['observations']
    check(list(observed)==list(ORDER[:len(observed)])==list(log['captures']),'wrong shutter order')
    model,limits,_ = reach.constants()
    sequence = Sequence(model,limits,batch['station'])
    camera.reset()
    decisions = {}
    commands = []
    for i,(tag,row) in enumerate(observed.items()):
        key = log['captures'][tag]
        meta = r['checkpoints']['visual_'+tag]
        receipt = row['shutter']
        check(row['stamp']==key['stamp']==meta['t']==r['monitor'][STEPS[i]-1]['time_s'] and row['steps']==STEPS[i]
              and not meta['closures'] and not meta['edges']['newly_dead_edges']
              and np.allclose(row['jaws'],[0.,0.],atol=1.e-6,rtol=0.) and
              receipt['sensor']==observed['reference']['shutter']['sensor'],'incorrect stage readback')
        shutter.validate(receipt,receipt['sensor'],row['stamp'],i+1,'work')
        path = folder/(tag+'.npz')
        check(sha(path)==key['sha256'],'changed pixels')
        with np.load(path,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'non-optical payload')
            inputs = host.packet.packet('work',tuple(z[k] for k in z.files))
        token = optics.fingerprint(inputs)
        fresh = camera.read(inputs)
        call = row['call']
        check(row['digest']==token and row['stamp']==receipt['stamp'],'swapped frame')
        matching = fresh['result']==call['result'] and not fresh['late']
        current = decisions[tag] = dict(ms=row.get('ms',row.get('elapsed_ms')),reader_ms=call['ms'],
                                        replay=matching,accepted=row['consumed'],reason=row.get('refusal'))
        if not row['consumed']:
            check(i==len(observed)-1 and r['outcome']=='rejected','resumed after refusal')
            break
        check(matching and len(row['parts_ns'])==6 and min(row['parts_ns'])>0
              and row['ms']==sum(row['parts_ns'])*1.e-6 and row['ms']<=200.
              and 0<=call['ms']<=row['parts_ns'][3]*1.e-6,'unverified clock or inference')
        dec = sequence.observe(tag,row['stamp'],row['q'],token,fresh)
        check(dec==row['decision'],'command changed in replay')
        q = sequence.consume(row['stamp'],row['q'],True,row['ms'])
        if q is not None:
            check(tag in MOVES and np.array_equal(q,dec['goal_q']),'spurious command')
            commands.append(q)
        actual = None
        if tag in ORDER[2:]:
            side = log['scoring_sidecars'][tag]
            check(side['stamp']==row['stamp'],'stale tool score')
            actual = side['tcp']
        ref = nodes[row['steps']-1,0,11:13].mean(0)
        kind = {'adjusted':'near','settled':'verify'}.get(tag,tag)
        current.update(old.grade_point(kind,dec,ref,frame,model,actual),drift=dec['drift'])
        if tag in CLOSE:
            current['change_mm'] = dec['change_mm']
            current['prediction'] = projection(runtime,folder,tag,row,model,actual,frame,
                                                nodes[row['steps']-1])
    moves = r['moves']
    returned = motions(moves,commands,observed['reference']['q'],sequence.confirmed)
    completed = (r['outcome']=='completed' and r['passed'] and r['phase']=='complete' and log['ready']
                 and log['returned'] and log['confirmed'] and returned and len(nodes)==207
                 and all(not any(r['checkpoints']['release_'+str(k)]['counts'].values()) for k in range(5)))
    return dict(outcome=r['outcome'],error=r.get('error'),observations=decisions,support=stats,
                moved=bool(moves and moves[0]['accepted']),approached=bool(len(moves)>1 and moves[1]['accepted']),
                aligned=sequence.aligned,confirmed=sequence.confirmed,returned=bool(completed),
                passed=bool(completed and all(d['accurate'] for d in decisions.values())),closures=log['closures'])


def summarize(grades):
    stats = prior.summarize(grades)
    close = [r for g in grades.values() for key,r in g['observations'].items()
             if key in CLOSE and 'prediction' in r]
    adjusted = [r['prediction'] for g in grades.values() for key,r in g['observations'].items()
                if key in ADJUSTED and 'prediction' in r]
    n = len(close)
    stats.update(near=n,near_accurate=sum(r['accurate'] for r in close),
                 clearance_min_mm=min((r['mechanical']['clearance_mm'] for r in close),default=None),
                 max_target_change_mm=max((r['change_mm'] for r in close),default=None),
                 max_closed_mm=max((r['prediction']['closed_mm'] for r in close),default=None),
                 optical=sum(r['angles']['admissible'] for r in close),
                 fixture=sum(r['fixture']['blade'] for r in close),
                 q5_directions=sum(r['fixture']['tool'] for r in close),
                 max_chord_deg=max((max(r['chord_deg']) for r in close),default=None),
                 projected=len(adjusted),exact=sum(r['exact_three'] for r in adjusted),
                 intact=sum(r['intact'] for r in adjusted),
                 off_centre=sum(bool(r['off_centre']) for r in adjusted),
                 longest_mm=max((r['held_travel_mm'] for r in adjusted),default=None),
                 min_room_mm=min((r['room_mm'] for r in adjusted),default=None),
                 static_passed=sum(r['passed'] for r in adjusted),open_checks=0,advance_authority=False)
    stats['passed'] = bool(stats['passed'] and stats['shots']==stats['replayed']==stats['timely']
                           ==stats['accurate']==36 and n==stats['optical']==stats['q5_directions']
                           ==stats['near_accurate']==16 and stats['max_chord_deg']<=2.
                           and stats['max_target_change_mm']<=.05 and stats['max_closed_mm']<=.40
                           and stats['projected']==stats['exact']==stats['intact']==stats['static_passed']==8
                           and not stats['off_centre'] and stats['longest_mm']<=3. and stats['min_room_mm']>0.
                           and stats['completed']==4 and stats['support_steps']==828 and not stats['closures'])
    return stats


def score(experiment,pin):
    batch = verify(experiment,pin)
    out = experiment.OUT/'audit'
    runtime = native.LuaRuntime()
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          eye.channel(archive.constants()) as camera):
        grades = {k:audit(experiment.OUT/k,batch,camera,runtime) for k in SLOTS}
    stats = summarize(grades)
    verify(experiment,pin)
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(stats,scores=sha(out/'scores.json'),lock=pin,
                                 start=sha(experiment.OUT/'registration.json'),audit=sha(Path(__file__))))
    print(stats,flush=True)
