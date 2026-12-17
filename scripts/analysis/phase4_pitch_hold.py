"""One centred, stride-compatible WORK window at native HD angular sampling."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_work_hold as prior
from phase4_work_hold import HOME,ROOT,DATA,read,sha,emit,check,sensor,review,NAMES,images,work
import s2q2_pipe_v1 as io
import phase4_pitch_hold_worker as worker

ID = 'phase4_pitch_hold_v1'
OUT = DATA/ID
BASE = HOME/prior.ID
PIN = 'e418bf6fbcdb1f732c313ebb0957c5f4b15465ea48f0272a4a899427ca2e894d'
FOCUS = review.window.FOCAL
SCALE = work.FOCAL/FOCUS
SHAPE = tuple(32*int(n/(32*SCALE)) for n in work.SHAPE)
WORKER = Path(worker.__file__)


def registration():
    plan = prior.registration()
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==plan
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                             predictions=sha(prior.OUT/'predictions.json'))
          and proof==dict(prior.summarize(read(BASE/'scores.json')),lock=sha(BASE/'lock.json'),
                          scores=sha(BASE/'scores.json')) and proof['post']['actions']=={'missing':12}
          and SHAPE==worker.SHAPE and worker.K==(FOCUS,FOCUS,(SHAPE[1]-1)/2,(SHAPE[0]-1)/2)
          and sensor.channel is io.channel,'different field')
    files = [Path(__file__),Path(prior.__file__),WORKER]
    for key in ('start','lock','summary','scores'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(prior.OUT/p.name),'different evidence')
        files.append(p)
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(plan,id=ID,parent=PIN,focal=FOCUS,scale=SCALE,shape=list(SHAPE),
        design='Use the largest centred multiple of the native network stride (32) on each axis at '
               'the original HOLD angular pitch. No synthesis or padding. One fixed nearest measured '
               'ray per sample, no alternative proposal. Preserve the HD model, all original pair, '
               'width, confidence, cycle and time limits and the same 72 observations. Include optical '
               'conversion, packet transfer and inference. Compare after locking to both physical '
               'station widths and earlier missing observations. All exposures must be included, all '
               'available widths must be in band and mechanically consistent, missing-depth inputs '
               'must remain missing. Reused P1 development images, no online authority or timing credit.')


def axis(n,count):
    check((n,count) in zip(work.SHAPE,SHAPE) and count%32==0 and count*SCALE<=n<(count+32)*SCALE,
          'wrong angular window')
    exact = (n-1)/2+(np.arange(count)-(count-1)/2)*SCALE
    i = np.rint(exact).astype(int)
    check(i[0]>=0 and i[-1]<n and (np.diff(i)>0).all() and (i+i[::-1]==n-1).all()
          and np.max(np.abs(exact-i))<=.5,'unsupported ray')
    return i


def sample(pair):
    rgb,z = pair
    check(rgb.shape==(*work.SHAPE,3) and z.shape==work.SHAPE and rgb.dtype==np.uint8
          and z.dtype==np.float32 and np.isfinite(z).all() and z.min()>=0. and z.max()<.30,'invalid frame')
    index = np.ix_(*(axis(n,c) for n,c in zip(work.SHAPE,SHAPE,strict=True)))
    return rgb[index],z[index]


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    predictions = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE),io.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for n,name in enumerate(NAMES):
            record = predictions[name] = {}
            for key,raw in images(*divmod(n,4)).items():
                t0 = perf_counter_ns()
                pair = tuple(map(sample,raw))
                ids = [sensor.optics.fingerprint(p) for p in pair]
                result = ask(FOCUS,pair)
                record[key] = dict(ids=ids,reply=result,ms=(perf_counter_ns()-t0)*1.e-6)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def one(i,j,records):
    inputs = {k:tuple(map(sample,pair)) for k,pair in images(i,j).items()}
    with patch.object(review,'images',return_value=inputs):
        return review.one(i,j,records)


def summarize(rows):
    report = review.summarize(rows)
    used = {}
    for role in ('reference','uncut','post'):
        subset = [v[role] for v in rows.values() if role in v]
        used[role] = {str(pair):sum(v['pair']==pair for v in subset) for pair in review.PAIRS}
        check(sum(used[role].values())==report[role]['comparable'],'unknown column pair')
    return dict(report,used=used)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==NAMES,'incomplete history')
    rows = {name:one(*divmod(n,4),predictions[name]) for n,name in enumerate(NAMES)}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        for n in range(len(NAMES)):
            for pair in images(*divmod(n,4)).values():
                list(map(sample,pair))
        print('verified',plan['id'],len(plan['sources']),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
