"""Third open arrival after the confirmed closed placement. Optical diagnosis, never motion."""
import argparse
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_confirmed_rows_v1 as run
import phase4_confirmed_rows_audit as prior
from phase4_restart_correspondence import (read,emit,sha,lock,check,SLOTS,DATA,ROOT,HOME,exp,still,
                                             dual,flow,select,material,detector)
from phase4_common_row_hold import span,identical,agree,incompatible
from phase4_confirmed_rows import core,repeat

ID = 'phase4_open_support_v1'
OUT = DATA/ID
PIN = 'e87480d4081887ebb155fbd3d7bda7ac2b10771009aa81600a8b51414b432933'
OPEN,END = 'third_open','third_arrival'
TAGS = still.chain.tags(2)[:6]
SOURCES = (TAGS[0],TAGS[1],OPEN)


def plan():
    p = run.OUT
    check(sha(p/'dual/summary.json')==PIN==sha(HOME/run.ID/'dual/summary.json')
          and sha(p/'dual/scores.json')==read(p/'dual/summary.json')['scores']
          and sha(p/'chain/lock.json')==read(p/'dual/start.json')['chain']
          and read(p/'chain/lock.json')==lock(p/'chain') and read(p/'lock.json')==run.seal()
          and sha(p/'lock.json')==read(p/'dual/start.json')['physical']
          and read(p/'registration.json')==run.registration(),'changed matched trial')
    files = [Path(__file__),*(Path(m.__file__) for m in
             (prior,run,still,still.wall.eye,detector,flow,run.bridge.clock,run.dual.optical))]
    return dict(id=ID,parent=PIN,physical=sha(p/'lock.json'),slots=list(SLOTS),sources=list(SOURCES),
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in files},
        authority=False,qualification=False,independent_trials=0,
        design='Two previously inspected rejections after a confirmed third opening. No wide '
        'shutter at the open endpoint. Reconstruct deployed decision and blade geometry on 519 '
        'and 534. From both accepted approach images and the open image independently track '
        'the inner column to the same new exposure. Combine each with the original loaded outer '
        'column. Check equality, three or more rows, visibility, pairwise one-pixel consistency, '
        'absolute and all relative span checks. Measure any contradictory landmark on a shared '
        'outer row. Score actual spans only after the diagnostic optical seal. Keep all refusals.')


def observe(n,ask,station):
    root = run.OUT
    files = read(root/'lock.json')
    d = read(dual.evidence(root/n,files,'run.json'))
    cycle = d['cycles']['2']
    held = read(root/'chain/predictions.json')[n]['cycles']['2']['hold']
    check(list(held)==list(TAGS) and d[END]['steps']==534 and d[OPEN]['steps']==519
          and 'dual_'+END not in d and d[OPEN]['consumed'] and not d[END]['consumed']
          and all(d['row_evidence'][k]['clock']['functional'] for k in TAGS[2:4]),'unexpected endpoint')
    a = d['observations']['arrival']
    frames = {k:dual.image(root/n,files,k,(a if k=='arrival' else d[k])['digest']) for k in ('arrival',*TAGS)}
    origin,loaded = exp.adjacent.PRIMARY(ask,None,frames['arrival'])
    check(loaded['reply']==d['hold']['arrival']['reply'],'different loading')
    events = {k:repeat.READ(ask,origin,select(frames[k]),frames[END],True)[2] for k in SOURCES}
    e = events[OPEN]
    check(core(e)==core(held[END])==core(cycle['hold'][END]) and not e['timing']['functional']
          and all(v['ids']==e['ids'] and v['initial_reply']==e['initial_reply']
                  and v['adjacent']['ids']==[held[k]['ids'][1],e['ids'][1]] for k,v in events.items()),
          'changed arrival reading')
    base = e['initial_reply']
    candidates = []
    for key,v in events.items():
        current = detector.paired(base['current'],v['adjacent']['reply']['current'])
        current['measurement'] = span(base,current)
        candidates.append(current)
    current = candidates[0]
    prior_views = [held[k]['reply']['current'] for k in TAGS[:-1]]
    rows = current['measurement']['rows']
    same = all(identical(current,q) for q in candidates)
    rel = {k:span(v,current) for k,v in zip(TAGS,prior_views)}
    agreement = len(rows)>=3 and agree(prior_views+[current],rows)
    alarm = e['supplement']['direct'] if 'supplement' in e else e['adjacent']['anchored']
    raw = span(base,alarm)
    wrong = incompatible(alarm,prior_views+[current],[k for k in rows if k in raw['rows']])
    with still.wall.eye.channel(*still.trial.first.archive.constants()) as camera:
        charts = still.read_chart(camera,frames,(OPEN,END))
    geometry = {}
    with run.bridge.timeline(d):
        for i,k in enumerate((OPEN,END),4):
            try:
                value = still.chain.inspect(d[k],charts[k],cycle['proof'],2,i,station,
                                            still.trial.first.reach.constants()[0])
                geometry[k] = dict(observed=True,encoder_mm=value['encoder_mm'])
            except ValueError as exc:
                geometry[k] = dict(observed=False,reason=str(exc))
    check(charts[OPEN]['result']==cycle['images'][OPEN]['result'] and geometry[OPEN]['observed']
          and charts[END]['result']['digest']==d[END]['digest'],'changed open chart')
    return dict(images=[a['digest'],*(d[k]['digest'] for k in TAGS)],ticks=[d[k]['steps'] for k in TAGS],
        rows=rows,measurements=[v['measurement'] for v in candidates],same=same,agree=agreement,
        relative=rel,raw=raw,wrong=wrong,geometry=geometry,authority=False,wide=False)


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    hd = exp.hd
    station = read(run.OUT/'registration.json')['station']
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'different worker')
        result = {n:observe(n,ask,station) for n in SLOTS}
    check(cfg==plan(),'changed inputs')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(n,q):
    folder = run.OUT/n
    files = read(run.OUT/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
        check(len(nodes)==len(tcp)==534 and d['closures']==2 and len(d['cycles']['2']['actions'])==4
              and q['images']==[d['observations']['arrival']['digest'],*(d[k]['digest'] for k in TAGS)]
              and q['ticks']==[d[k]['steps'] for k in TAGS],'unpaired arrival')
        def measure(v,j=144):
            return still.material.grade(v,nodes[j-1],nodes[-1])
        return dict(q,original=measure(q['raw']),actual=[measure(m) for m in q['measurements']],
            relative_actual={k:measure(v,d[k]['steps']) for k,v in q['relative'].items()},
            material=material.spans(nodes[143],nodes[-1]),
            fixed=bool(np.array_equal(tcp[483:],np.broadcast_to(tcp[483],tcp[483:].shape))))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing arrival')
    local = geometry = correct = 0
    for q in rows.values():
        check(not q['wide'] and not q['authority'] and q['ticks']==[499,500,515,516,519,534]
              and len(set(q['images']))==7 and len(q['measurements'])==len(SOURCES)
              and list(q['relative'])==list(TAGS[:-1]),'unbound sample')
        ok = (q['same'] and q['agree'] and q['wrong'] and len(q['rows'])>=3 and
              all(m['rows']==q['rows'] and m['action']=='in_band'
                  for m in [*q['measurements'],*q['relative'].values()]))
        local += int(bool(ok))
        geometry += q['geometry'][END]['observed']
        correct += int(bool(ok and q['fixed'] and all(x['action']=='in_band' for x in q['material'].values())
                       and all(x and x['agrees'] for x in [*q['actual'],*q['relative_actual'].values()])))
    return dict(n=len(rows),local=local,geometry=geometry,confirmed_locally=correct,wide=0,closures_added=0,
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json') and sha(OUT/'lock.json')==pin
          and not (OUT/'scores.json').exists(),'different or already scored observation')
    rows = {n:grade(n,x) for n,x in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = p.parse_args()
    predict() if args.predict else score(args.score)
