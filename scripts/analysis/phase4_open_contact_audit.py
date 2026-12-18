"""Independent capture and solver validation. Never grant control authority."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

import phase4_open_mechanics as engine
from phase4_open_mechanics import capture,read,sha,emit,check,loads,ROOT,HOME,SLOTS,lab

ID,OUT = capture.ID,capture.OUT
RAW = '0c8f2760c1378340ccee5aaafb5836597ad92919aa1b455f8eb59b4989a85984'
HISTORY = 'd7795815e31dc72262031d500eff6d4fa7a0bdd238a03855a011d96541cd59f1'


def plan():
    previous = HOME/loads.ID
    check(sha(previous/'summary.json')==HISTORY and
          read(previous/'summary.json')['scores']==sha(previous/'scores.json')
          and read(previous/'start.json')==loads.plan(),'changed load archive')
    files = [Path(m.__file__) for m in (engine,capture,capture.baseline.audit,engine.monitor,
             engine.transfer,engine.transfer.study,engine.transfer.adaptive,loads)]
    files.extend((Path(__file__),previous/'scores.json',previous/'summary.json',
                  ROOT/'config/task/cut_task.json',ROOT/'scripts/task/ground_truth.py'))
    return dict(id=ID,raw=RAW,source=capture.PARENT,baseline=HISTORY,physics=lab.PHYSICS,
        sources={**loads.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Independent replay after inspection of two pilot slots. Require the four completed '
               'uncut releases and matching 128-tick loads, then replay from two outside open '
               'states. Require matching contact IDs and surfaces and positions through the next '
               '30 setup ticks and all 128 loaded ticks. Check strain, persistent IDs and drift. '
               'Use the same prescribed central breaks at steps 196 and 300, then the earlier '
               '0.025 mm per tick travel after step 353. Require each original slip alarm at '
               'the same tick and drift, with no live cutter or motion during these replays.')


def replay(slot):
    world = engine.OpenReplay(OUT/slot)
    return engine.simulate(world,engine.BASE,'even',compare=True)


def verify(row,prior):
    v = row['verification']
    check(v['steps']==158 and v['contacts']==316 and v['max_node_mm']<1.e-6 and
          v['max_slip_error_mm']<1.e-6 and v['max_strain_error']<1.e-8,'changed preload history')
    check(row['position_mm']==list(engine.BASE) and row['mode']=='even' and not row['completed']
          and row['last_tick']==prior['steps'] and row['alarms']==prior['alarms']==['psm3:slip']
          and row['retained']==prior['retained'] and row['supported_mm']==prior['supported_mm']
          and np.allclose(row['slip_mm'],prior['drift_mm'],atol=1.e-6,rtol=0.)
          and np.allclose(row['transfer_mm'],prior['transport_mm'],atol=1.e-6,rtol=0.),
          'different relaxation stop')


def summarize(rows):
    check(list(rows)==list(SLOTS),'incomplete subjects')
    observed = capture.baseline.audit.summarize({s:r['live'] for s,r in rows.items()})
    check(observed['passed'] and observed['preload']==read(HOME/capture.baseline.ID/'summary.json')['preload'],
          'preload or release changed')
    prior = read(HOME/loads.ID/'scores.json')
    for slot,row in rows.items():
        verify(row['replay'],prior[capture.baseline.ID+'/'+slot]['equal'])
    records = [r['replay'] for r in rows.values()]
    return dict(slots=len(rows),live_preloads=observed['loaded'],live_released=observed['released'],
                prescribed_alarms=len(records),supported_mm=[r['supported_mm'] for r in records],
                measured_steps=sum(r['verification']['steps'] for r in records),
                matched_contacts=sum(r['verification']['contacts'] for r in records),
                worst_mm=max(r['verification']['max_node_mm'] for r in records),
                reproduced=True,new_cuts=0,authority=False,qualification=False)


def score():
    batch = read(OUT/'registration.json')
    check(sha(OUT/'lock.json')==RAW and read(OUT/'lock.json')==capture.seal()
          and batch==capture.registration() and batch['shutter']==sha(OUT/'combined.lua'),
          'invalid collection')
    info = plan()
    emit(OUT/'review.json',info)
    live = {s:capture.baseline.audit.grade(capture,s,batch) for s in SLOTS}
    with ProcessPoolExecutor(4) as pool:
        records = dict(zip(SLOTS,pool.map(replay,SLOTS),strict=True))
    emit(OUT/'baseline.json',records)
    rows = {s:dict(live=live[s],replay=engine.grade(records[s])) for s in SLOTS}
    emit(OUT/'scores.json',rows)
    report = summarize(rows)
    check(info==plan() and capture.seal()==read(OUT/'lock.json'),'changed replay')
    emit(OUT/'summary.json',dict(report,review=sha(OUT/'review.json'),scores=sha(OUT/'scores.json'),
                                 baseline=sha(OUT/'baseline.json'),raw=RAW))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:]==['--score',RAW],'expected collection digest')
    score()
