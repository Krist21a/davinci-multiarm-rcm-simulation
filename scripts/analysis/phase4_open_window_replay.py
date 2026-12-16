"""Held P1 archives only. Isolate open-jaw WORK readings before accessing scoring sidecars."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_entry_window as entry
from run_phase4_entry_window import ROOT,HOME,DATA,check,sha,read,emit,host,wide,SLOTS
import phase4_open_window as eye
from phase4_open_window import window
from phase4_triplet_read import RAW,rig,SCHEDULE,paired,archive,old

ID = 'phase4_open_window_v1'
OUT = DATA/ID
PRIOR = HOME/entry.ID
PARENT = 'a7a03884401daeec379de960141d06db557bdf57fdfd710ee871c42aba44cf41'


def plan():
    history = read(wide.TRIPLET/'start.json')
    baseline = read(wide.TRIPLET/'summary.json')
    recent = read(PRIOR/'audit/summary.json')
    check(sha(wide.TRIPLET/'summary.json')==wide.OLDER and baseline['identical']==8
          and baseline['lock']==sha(wide.TRIPLET/'lock.json') and
          read(wide.TRIPLET/'lock.json')['start']==sha(wide.TRIPLET/'start.json')
          and list(history['frames'])==rig.NAMES and history['order']==[list(x) for x in SCHEDULE]
          and sha(PRIOR/'audit/summary.json')==PARENT and recent['motion']['shots']==22
          and recent['physical']==sha(PRIOR/'lock.json')==sha(entry.OUT/'lock.json')
          and read(PRIOR/'lock.json')['registration.json']==sha(PRIOR/'registration.json'),
          'unverified history')
    inputs = [wide.TRIPLET/k for k in ('start.json','lock.json','summary.json')]
    inputs += [PRIOR/k for k in ('registration.json','lock.json','audit/summary.json')]
    inputs += [Path(__file__),Path(eye.__file__),eye.model.GEOMETRY,Path(eye.model.__file__),
               Path(eye.metal.__file__),Path(eye.wall.__file__),Path(window.__file__)]
    sources = read(PRIOR/'registration.json')['acquisition_sources']
    sources.update(history['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in inputs})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed parameters')
    slots = {n:[key for kind,_,key in SCHEDULE if kind!='review'] for n in rig.NAMES}
    lock = read(PRIOR/'lock.json')
    for n in SLOTS:
        slots['live_'+n] = [tag for tag in entry.old.control.ORDER if n+'/'+tag+'.npz' in lock]
    check(sum(map(len,slots.values()))==158,'incorrect coverage')
    return dict(id=ID,slots=slots,sources=sources,shape=list(window.SHAPE),
                protocol='One new isolated sensor. Use all 136 archived WORK shutters in eight paired '
                'histories (32 already advanced open, 104 closed), then 22 closed entry shutters. '
                'Measure open jaw shape and tip from this exposure alone using unchanged metal and '
                'bilateral rim calibration. Inference on native central pixels, no resizing. No input '
                'of jaw state, order, movement, extrinsics or mechanical endpoints to reader. '
                'Require matching jaw state on all 158, no closed tip output, no late calls over '
                '200 ms. Reset independently before each image. Challenge every reading with its '
                'duplicate, missing depth after reset, then the original without reset. All three '
                'must fail after a bound original. Require all 32 open estimates, '
                'coarse error <=0.40 mm and refined error strictly below 0.05 mm vs same-frame tool, '
                'exact agreement with full-frame open reading. Verdict sealed before scoring. '
                'This is a historical transport and sensor test, not a fresh near opening, advance, '
                'closure, movement permission or qualification.')


def load(slot,key):
    if slot.startswith('live_'):
        n = slot[5:]
        pin = read(PRIOR/'lock.json')[n+'/'+key+'.npz']
        with patch.dict(host.packet.VIEWS,work=window.VIEW):
            arrays = paired.load(entry.OUT/n,key,dict(sha256=pin,role='work'))
        return arrays,pin
    meta = read(wide.TRIPLET/'start.json')['frames'][slot][key]
    return paired.load(RAW/slot,key,meta),meta['sha256']


def negatives(reader,arrays):
    repeat = reader.read(arrays)
    reader.reset()
    rgb,z,valid = arrays
    missing = reader.read((rgb,np.zeros_like(z),np.zeros_like(valid)))
    stopped = reader.read(arrays)
    check(all(not c['result']['bound'] and not c['late'] for c in (repeat,missing,stopped)),
          'accepted replay, missing depth or restart')
    return 3


def predict(protocol):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    rows = {}
    with eye.channel(archive.constants()) as reader:
        for n,keys in protocol['slots'].items():
            records = rows[n] = {}
            for key in keys:
                reader.reset()
                original,pin = load(n,key)
                arrays = original if n.startswith('live_') else window.crop(original)
                call = reader.read(arrays)
                records[key] = dict(sha256=pin,call=call)
                records[key]['negatives'] = negatives(reader,arrays) if call['result']['bound'] else 0
    emit(OUT/'predictions.json',rows)
    check(plan()==protocol,'changed during prediction')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def truth(n,key,pin):
    if n.startswith('live_'):
        folder = entry.OUT/n[5:]
        check(sha(folder/'run.json')==read(PRIOR/'lock.json')[n[5:]+'/run.json'],'changed entry')
        log = read(folder/'run.json')
        row = log['observations'][key]
        check(not log['closures'] and log['closed'] and pin==log['captures'][key]['sha256']
              and np.allclose(row['jaws'],0.,rtol=0.,atol=1.e-6),'unverified closed jaws')
        return 'closed',None
    folder = RAW/n
    check(sha(folder/'run.json')==read(wide.TRIPLET/'start.json')['receipts'][n]['run.json'],
          'changed jaw labels')
    jaw,tcp,_,_ = old.legacy.labels(folder,read(folder/'run.json'),key,pin)
    return jaw,tcp


def compare(arrays,constants,fixed,tcp,obs):
    v = eye.wall.observe(*arrays,constants[0],fixed['rim'])
    if not (v['observed'] and obs.get('observed') and obs['jaw']=='open'):
        return dict(match=False,coarse_mm=None,tip_mm=None)
    same = all(v[k]==obs[k] for k in ('tip_m','edge_m','rough_m'))
    return dict(match=same,coarse_mm=archive.distance(obs['rough_m'],tcp),
                tip_mm=archive.distance(obs['tip_m'],tcp))


def summary(rows):
    opened = [r for r in rows if r['jaw']=='open']
    closed = [r for r in rows if r['jaw']=='closed']
    check(len(rows)==158 and len(opened)==32 and len(closed)==126,'missing observations')
    measured = [r for r in opened if r['match']]
    good = sum(r['tip_mm']<.05 and r['coarse_mm']<=.40 for r in measured)
    matched = sum(r['correct'] for r in rows)
    negative = sum(r['negatives'] for r in rows)
    leaks = sum(not r['withheld'] for r in closed)
    worst = max(r['ms'] for r in rows)
    return dict(observed=len(rows),jaw_matches=matched,after_advance=len(opened),identical=len(measured),
                within=good,closed=len(closed),closed_leaks=leaks,negatives=negative,
                max_tip_mm=max((r['tip_mm'] for r in measured),default=None),
                max_coarse_mm=max((r['coarse_mm'] for r in measured),default=None),max_ms=worst,
                passed=matched==158 and worst<=200. and not leaks and good==32 and negative==474,
                new_families=0,near_openings=0,authority=False,qualification=False)


def score(protocol,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==protocol and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')),'changed predictions')
    rows = read(OUT/'predictions.json')
    check(list(rows)==list(protocol['slots']),'changed coverage')
    constants = archive.constants()
    fixed = eye.model.calibration()
    grades = []
    for n,records in rows.items():
        check(list(records)==protocol['slots'][n],'wrong chronology')
        for key,item in records.items():
            raw,digest = load(n,key)
            inputs = raw if n.startswith('live_') else window.crop(raw)
            jaw,tcp = truth(n,key,digest)
            call = item['call']
            obs = call['result']
            check(item['sha256']==digest and obs['digest']==host.optics.fingerprint(inputs)
                  and 0.<call['ms'] and call['late']==(call['ms']>200.)
                  and item['negatives']==(3 if obs['bound'] else 0),
                  'unverified observation')
            grade = dict(slot=n,key=key,jaw=jaw,ms=call['ms'],negatives=item.get('negatives',0),
                         correct=obs['bound'] and obs['jaw']==jaw,
                         withheld=not obs.get('observed') and all(obs.get(k) is None for k in
                                                               ('tip_m','rough_m','edge_m')))
            if jaw=='open':
                grade.update(compare(raw,constants,fixed,tcp,obs))
            grades.append(grade)
    results = summary(grades)
    check(sha(OUT/'lock.json')==pin and plan()==protocol,'changed evidence')
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(results,lock=pin,scores=sha(OUT/'scores.json')))
    print(results,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--score')
    mode.add_argument('--check',action='store_true')
    args = parser.parse_args()
    protocol = plan()
    if args.check:
        print('verified',ID,len(protocol['sources']))
    elif args.score:
        score(protocol,args.score)
    else:
        predict(protocol)
