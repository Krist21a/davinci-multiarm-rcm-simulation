"""Evaluate every stride-four alignment on the same locked WORK exposure pairs."""
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_pitch_hold as prior
from phase4_pitch_hold import (HOME,ROOT,DATA,read,sha,emit,check,sensor,review,NAMES,images,work,
                               FOCUS,SCALE,SHAPE,io)
import phase4_hold_alignment_worker as worker

ID = 'phase4_hold_alignment_v1'
OUT = DATA/ID
BASE = HOME/prior.ID
PIN = 'dee037b5452c8af1d10a0483f37eebf2de57c1701d158d41872eedc71910d68a'
WORKER = Path(worker.__file__)
KEYS = [str(i) for i in range(len(worker.OFFSETS))]


def registration():
    plan = prior.registration()
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==plan
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                             predictions=sha(prior.OUT/'predictions.json'))
          and proof==dict(prior.summarize(read(BASE/'scores.json')),lock=sha(BASE/'lock.json'),
                          scores=sha(BASE/'scores.json')) and proof['post']['actions']=={'in_band':8,'missing':4}
          and len(KEYS)==len({(x%4,y%4) for x,y in worker.OFFSETS})==16
          and worker.OFFSETS[0]==(0,0),'different comparison')
    files = [Path(__file__),Path(prior.__file__),WORKER]
    for key in ('start','lock','summary','scores'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(prior.OUT/p.name),'different evidence')
        files.append(p)
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(plan,id=ID,parent=PIN,offsets=[list(p) for p in worker.OFFSETS],
        design='Development sweep prompted by four unavailable paired checks at the 0.1 mm guide. '
               'Evaluate each of 16 stride-four phases as a single fixed WORK crop for the complete '
               'history. Same focal length, measured pixels and predeclared limits. Offset the optical '
               'principal point with the crop. No padding, extrapolation, substitution, best-of-frame '
               'selection, extra motion, or online authority. Require exact reproduction of the central '
               'baseline excluding clock values. For each offset require all 16 references, 16 uncut '
               'controls and 12 physical post-cut pairs in band, independently checked against support, '
               '28 blank depth cases refused, all 72 calls <=200 ms. Keep all four interruptions. '
               'Report every passing offset in registered order. A fixed choice for new development '
               'would minimize squared offset, then use registration order, without looking at timings.')


def axes(index):
    fx,fy,cx,cy = worker.intrinsics(index)
    check(fx==fy==FOCUS,'changed focal length')
    coords = []
    for n,count,principal,offset in zip(work.SHAPE,SHAPE,(cy,cx),worker.OFFSETS[index][::-1],strict=True):
        rays = np.arange(count)-principal
        exact = (n-1)/2+rays*SCALE
        pixels = np.rint(exact).astype(int)
        original = prior.axis(n,count)
        shared = np.arange(count)+offset
        inside = (shared>=0)&(shared<count)
        check(pixels[0]>=0 and pixels[-1]<n and (np.diff(pixels)>0).all()
              and np.max(np.abs(exact-pixels))<=.5 and inside.sum()==count-abs(offset)
              and np.array_equal(pixels[inside],original[shared[inside]]),'changed common ray or missing margin')
        coords.append(pixels)
    return np.ix_(*coords)


def select(raw,axis):
    rgb,z = raw
    check(rgb.shape==(*work.SHAPE,3) and z.shape==work.SHAPE and rgb.dtype==np.uint8
          and z.dtype==np.float32 and np.isfinite(z).all() and z.min()>=0. and z.max()<.30,'invalid frame')
    return rgb[axis],z[axis]


def transmit(stream,index,pair):
    worker.intrinsics(index)
    stream.write(bytes([index]))
    SEND(stream,FOCUS,pair)


SEND = io.send


def predict():
    plan = registration()
    grids = [axes(i) for i in range(16)]
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    predictions = {k:{} for k in KEYS}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=transmit),io.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for n,name in enumerate(NAMES):
            packets = images(*divmod(n,4))
            for index,axis in enumerate(grids):
                record = predictions[str(index)][name] = {}
                for key,raw in packets.items():
                    t0 = perf_counter_ns()
                    pair = tuple(select(p,axis) for p in raw)
                    ids = [sensor.optics.fingerprint(p) for p in pair]
                    result = ask(index,pair)
                    check(result.pop('alignment')==index,'misrouted reply')
                    record[key] = dict(ids=ids,reply=result,ms=(perf_counter_ns()-t0)*1.e-6)
            print('history',n+1,flush=True)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def without_clocks(rows):
    return {name:{role:{k:v for k,v in sample.items() if k!='ms'} for role,sample in row.items()}
            for name,row in rows.items()}


def summarize(rows):
    check(list(rows)==KEYS and without_clocks(rows['0'])==without_clocks(read(BASE/'scores.json')),
          'changed centre or phase coverage')
    results = {k:prior.summarize(v) for k,v in rows.items()}
    passed = [int(i) for i,v in results.items() if v['passed']]
    def norm(i):
        x,y = worker.OFFSETS[i]
        return x*x+y*y,i
    selected = min(passed,key=norm,default=None)
    return dict(phases=results,calls=sum(v['calls'] for v in results.values()),eligible=passed,choice=selected,
                passed=bool(passed),authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==KEYS and all(list(p)==NAMES for p in predictions.values()),'incomplete history')
    rows = {key:{} for key in KEYS}
    with patch.object(review,'support',lru_cache(maxsize=32)(review.support)):
        for n,name in enumerate(NAMES):
            ij = divmod(n,4)
            raw = images(*ij)
            for key in KEYS:
                axis = axes(int(key))
                inputs = {role:tuple(select(p,axis) for p in pair) for role,pair in raw.items()}
                with patch.object(review,'images',return_value=inputs):
                    rows[key][name] = review.one(*ij,predictions[key][name])
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('eligible',report['eligible'],'choice',report['choice'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        print('verified',plan['id'],len([axes(i) for i in range(16)]),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
