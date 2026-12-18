"""Translate PSM3 before open entry and test bilateral support under the original pulse schedule."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

import phase4_open_contact_audit as audit
from phase4_open_contact_audit import ROOT,HOME,engine,read,sha,check,emit,SLOTS,capture
from phase4_open_mechanics import DATA,lock

ID = 'phase4_right_grasp_dynamics_v1'
OUT = DATA/ID
PIN = '5305d85701faf21863ba459d2f8588f5ae520f7e46112ce704ae5ccbd370b766'
ANCHOR = HOME/'phase4_arm_lead_v1'
PARENT = '09cb91dba30264bf5b04e1057956721a2ff69c5d16429a012eab258f99a51af3'
POSITIONS = [list(engine.BASE)]+[[d,s] for d in (2.6,2.9,3.1)
             for s in (2.9125,3.2125,3.5125) if (d,s)!=engine.BASE]+[[3.2,3.2125]]


def plan():
    root = HOME/capture.ID
    report = read(root/'summary.json')
    check(sha(root/'summary.json')==PIN and sha(root/'lock.json')==audit.RAW and
          read(root/'review.json')==audit.plan() and report['review']==sha(root/'review.json')
          and report['scores']==sha(root/'scores.json') and audit.summarize(read(root/'scores.json'))['reproduced']
          and sha(ANCHOR/'summary.json')==PARENT and sha(ANCHOR/'scores.json')==read(ANCHOR/'summary.json')['scores'],
          'unverified baseline')
    files = [Path(__file__),Path(audit.__file__),root/'summary.json',root/'lock.json',root/'scores.json',
             root/'review.json',ANCHOR/'scores.json',ANCHOR/'summary.json']
    return dict(id=ID,source=PIN,slots=SLOTS,positions_mm=POSITIONS,
        sources={**audit.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Compare the original and nine new PSM3 entries in each of four captured open states. '
               'Use measured gripper aperture and rotations and fixed left reseat trajectory. Depth '
               'moves in four increments along -u. Shift the full approach along v. Keep native PBD, '
               'jaw opening, 2.50 mm deep contacts, all original points including departed ones, '
               '0.15 mm slip alarm, 0.20 mm preload and strain checks. Apply prescribed breaks 3/5 '
               'at ticks 196/300, then five 0.30 mm inward waypoints per arm from tick 353 over 30 '
               'protected pairs at 0.05 mm, two ticks per pair, and six hold ticks. Stop scoring at '
               'first issue. Credit only fully checked pairs. Require earlier 0.1 mm right slip alarm '
               'within 1e-6 mm on the original pulse profile. A candidate requires four fully supported '
               'finishes. Rank by lower maximum drift then shorter shift. No IK, RCM, optical inference, '
               'new cuts, actual robot or autonomous recovery claim.')


def run_one(job):
    s,i = job
    world = engine.OpenReplay(capture.OUT/s)
    return engine.simulate(world,POSITIONS[i],'pulse',compare=i==0)


def predict():
    info = plan()
    check(capture.seal()==read(HOME/capture.ID/'lock.json') and sha(capture.OUT/'lock.json')==audit.RAW,
          'altered capture')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {key:[] for key in SLOTS}
    jobs = [(s,i) for i in range(len(POSITIONS)) for s in SLOTS]
    with ProcessPoolExecutor(6) as pool:
        for (s,i),record in zip(jobs,pool.map(run_one,jobs),strict=True):
            rows[s].append(record)
            if s==SLOTS[-1]:
                print('records',(i+1)*len(SLOTS),flush=True)
    check(capture.seal()==read(HOME/capture.ID/'lock.json') and plan()==info,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def review(r,position):
    check(r['position_mm']==position and r['mode']=='pulse','changed position or cadence')
    tick = r['last_tick']
    clean = tick-int(bool(r['alarms']))
    full = clean==419
    check(type(tick) is int and -30<tick<=419 and (full or r['alarms'])
          and r['completed']==full and r['supported_mm']==.05*(min(60,max(0,clean-353))//2),
          'invalid stopping point or unverified final pair')
    if full:
        check(len(r['transfer_mm'])==len(r['minimum_deep'])==len(r['retained'])==len(r['max_drift_mm'])==2
              and min(r['transfer_mm'])>=.16 and min(r['minimum_deep'])>=2 and min(r['retained'])>=3
              and max(r['max_drift_mm'])<.15 and r['peak_strain']<=.25,'unverified support')
    if position==POSITIONS[0]:
        v = r['verification']
        check(v['steps']==158 and v['contacts']==316 and v['max_node_mm']<1.e-6
              and v['max_strain_error']<1.e-8 and v['max_slip_error_mm']<1.e-6,'changed preload')


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(g)==len(POSITIONS) for g in rows.values()),'missing runs')
    saved = read(ANCHOR/'scores.json')['records'][engine.loads.prior.TRIAL]['pulse']
    base = rows[SLOTS[1]][0]
    check(base['last_tick']==353+saved['steps'] and base['alarms']==saved['alarms']
          and base['retained']==saved['retained'] and np.allclose(base['slip_mm'],saved['drift_mm'],
          atol=1.e-6,rtol=0.),'unmatched pulse alarm')
    groups = []
    for i,position in enumerate(POSITIONS):
        records = [group[i] for group in rows.values()]
        for row in records:
            review(row,position)
        complete = sum(r['completed'] for r in records)
        groups.append(dict(position_mm=position,loaded=sum(r['last_tick']>128 for r in records),
            started=sum(r['last_tick']>353 for r in records),completed=complete,
            supported_mm=[r['supported_mm'] for r in records],alarms=[r['alarms'] for r in records],
            worst_slip_mm=max(max(r['max_drift_mm']) for r in records) if complete==4 else None))
    candidates = [g for g in groups[1:] if g['completed']==4]
    def rank(g):
        return g['worst_slip_mm'],np.linalg.norm(np.array(g['position_mm'])-engine.BASE)
    return dict(groups=groups,trials=len(groups)*4,completed=sum(g['completed'] for g in groups),
                eligible=len(candidates),selected=min(candidates,key=rank,default=None),
                prescribed_breaks=True,live_changes=0,new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and plan()==read(OUT/'start.json'),'unsealed dynamics')
    rows = {k:[engine.grade(r) for r in group] for k,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print([(g['position_mm'],g['supported_mm']) for g in report['groups']],report['eligible'],
          sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected dynamics seal')
        score(sys.argv[2])
