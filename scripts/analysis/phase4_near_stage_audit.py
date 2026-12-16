"""Audit completed or refused closed alignment after sealing all the images and scores."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_closed_stage_audit as prior
from phase4_closed_stage_audit import (stage,geo,read,sha,emit,check,reach,archive,shutter,window,
                                       host,optics,SLOTS,verify,mechanics)
import phase4_near_observer as eye
from phase4_near_sequence import Sequence,ORDER,STEPS,geometry

CLOSE = ('near','verify')


def grade_point(tag,decision,ref,frame,model,actual=None):
    if tag not in CLOSE:
        return prior.grade_point(decision,ref,frame,actual)
    pose = geo.array(actual,(3,4))
    position = geo.array(decision['entrance'],(3,))
    tip = geo.array(decision['tip'],(3,))
    target = ref-.001*frame[1]
    axes = [stage.direction_error(geo.array(decision[k],(3,)),axis)
            for k,axis in zip(('u','v'),frame[:2],strict=True)]
    errors = dict(row0_mm=stage.distance(geo.array(decision['row0'],(3,)),ref),
                  setback_mm=stage.distance(position,target),actual_mm=stage.distance(pose[:,3],target),
                  tip_mm=stage.distance(tip,pose[:,3]),visual_mm=stage.distance(tip,position),
                  encoder_mm=decision['encoder_gap_mm'])
    actual_alignment = geometry(model,pose,ref,*frame[:2])
    return dict(errors,axes_deg=axes,mechanical=actual_alignment,
                accurate=max(errors.values())<=.40 and max(axes)<=5. and actual_alignment['ok'])


def motions(moves,commands,ready,confirmed):
    """A decision that failed to complete must never appear as a later movement."""
    allowed = commands+([ready] if confirmed else [])
    check(len(moves)<=len(allowed) and len(allowed)<=4,'unconfirmed move')
    for i,move in enumerate(moves):
        check(move['closed'] and (i==len(moves)-1 or move['accepted'])
              and np.allclose(move['q'],allowed[i],rtol=0.,atol=1.e-6 if i==3 else 0.),
              'unbound or repeated motion')
    return len(moves)==4 and confirmed and all(m['accepted'] for m in moves)


def audit(folder,batch,camera):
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
        check(row['digest']==token,'swapped frame')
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
            check(tag in ('stage','confirm','verify') and np.array_equal(q,dec['goal_q']),'spurious command')
            commands.append(q)
        actual = None
        if tag in ORDER[2:]:
            side = log['scoring_sidecars'][tag]
            check(side['stamp']==row['stamp'],'stale tool score')
            actual = side['tcp']
        ref = nodes[row['steps']-1,0,11:13].mean(0)
        current.update(grade_point(tag,dec,ref,frame,model,actual),drift=dec['drift'])
    moves = r['moves']
    returned = motions(moves,commands,observed['reference']['q'],sequence.confirmed)
    completed = (r['outcome']=='completed' and r['passed'] and r['phase']=='complete' and log['ready']
                 and log['returned'] and log['confirmed'] and returned and len(nodes)==191
                 and all(not any(r['checkpoints']['release_'+str(k)]['counts'].values()) for k in range(5)))
    return dict(outcome=r['outcome'],error=r.get('error'),observations=decisions,support=stats,
                moved=bool(moves and moves[0]['accepted']),approached=bool(len(moves)>1 and moves[1]['accepted']),
                aligned=sequence.aligned,confirmed=sequence.confirmed,returned=bool(completed),
                passed=bool(completed and all(d['accurate'] for d in decisions.values())),closures=log['closures'])


def summarize(grades):
    stats = prior.summarize(grades)
    runs = list(grades.values())
    close = [d for r in runs for tag,d in r['observations'].items() if tag in CLOSE and 'mechanical' in d]
    stats.update(approached=sum(r['approached'] for r in runs),aligned=sum(r['aligned'] for r in runs),
                 near_scored=len(close),near_accurate=sum(d['accurate'] for d in close),
                 near_tip_mm=max((d['tip_mm'] for d in close),default=None),
                 near_max={k:max((d['mechanical'][k] for d in close),default=None)
                           for k in ('error_mm','lateral_mm','hinge_deg')},
                 clearance_min_mm=min((d['mechanical']['clearance_mm'] for d in close),default=None))
    stats['passed'] = bool(stats['passed'] and stats['near_accurate']==stats['near_scored']==8
                           and stats['shots']==stats['replayed']==stats['timely']==stats['accurate']==28
                           and stats['aligned']==stats['approached']==stats['completed']==4
                           and stats['support_steps']==764 and not stats['closures'])
    return stats


def score(experiment,pin):
    batch = verify(experiment,pin)
    out = experiment.OUT/'audit'
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          eye.channel(archive.constants()) as camera):
        grades = {k:audit(experiment.OUT/k,batch,camera) for k in SLOTS}
    stats = summarize(grades)
    verify(experiment,pin)
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(stats,scores=sha(out/'scores.json'),lock=pin,
                                 start=sha(experiment.OUT/'registration.json'),audit=sha(Path(__file__))))
    print(stats,flush=True)
