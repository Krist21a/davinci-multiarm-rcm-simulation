"""Global white balance and exposure on archived direct P1 wide frames. No motion."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_ray_range_replay as previous
from phase4_ray_range_replay import ROOT,rig,read,sha,emit,require,host,trial,entry,base

ID = 'phase4_native_balance_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/previous.ID
PIN = '42e7d002a9a3794e755d3a3f5283d204fdfaf1974c6f6b21887a45a92a29b577'
RANGES = (.30,.15)
BALANCES = [(1.,1.,1.),(.88,1.,1.12),(1.12,1.,.88)]
SETTINGS = [dict(gain=g,balance=list(b)) for g in (1.,.8,.6,.4) for b in BALANCES]


class Response:
    def __init__(self,setting,far):
        require(setting in SETTINGS and far in RANGES,'unregistered camera response')
        self.far = far
        self.basis = np.eye(3)
        self.lut = np.clip(np.rint(np.arange(256)[:,None]*setting['gain']*
                                   np.array(setting['balance'])),0,255).astype(np.uint8)

    def sample(self,wide,narrow):
        rgb,z = wide
        require(rgb.shape==(*z.shape,3) and rgb.dtype==np.uint8 and z.dtype==np.float32
                and np.isfinite(z).all() and (z>=0.).all() and (z<.30).all(),'invalid sensor exposure')
        result = np.empty_like(rgb)
        for i in range(3):
            result[...,i] = self.lut[rgb[...,i],i]
        return result,z if self.far==.30 else np.where(z>=self.far,np.float32(0.),z)


def registration():
    lock = read(HOME/'lock.json')
    summary = read(HOME/'summary.json')
    old = read(HOME/'start.json')
    require(sha(HOME/'summary.json')==PIN==sha(previous.OUT/'summary.json')
            and sha(HOME/'scores.json')==summary['scores'] and sha(HOME/'lock.json')==summary['lock']
            and lock['start']==sha(HOME/'start.json') and previous.registration()==old
            and all(sha(previous.OUT/k)==h for k,h in lock['files'].items())
            and host.K[-1]==.30,'range screen drift')
    paths = [Path(__file__),ROOT/'scripts/learn/render_twin_unprinted.py',
             ROOT/'scripts/learn/markerless_stage1_data.py',ROOT/'config/learn/phase4_wide_exposure_v1.json',
             *(HOME/k for k in ('start.json','lock.json','scores.json','summary.json'))]
    sources = dict(base.registration()['sources'],**old['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(id=ID,sources=sources,slots=rig.NAMES,parent=PIN,ranges=list(RANGES),settings=SETTINGS,
                design='Known P1 development exposures only. Four whole-camera levels with neutral, '
                       'cool and warm balance. All 12 fixed settings at original 300 mm. Separately '
                       'repeat at the previous diagnostic 150 mm range using all in-range depths '
                       'unchanged. Never use shorter range as a live fallback. One monotone LUT per '
                       'RGB channel over the entire frame including tools and background, no object '
                       'mask, no changes of geometry or sample phase. Never use narrow pixels for wide. '
                       'Require original control to reproduce eight no_aperture and shorter control to '
                       'reproduce the previous action trace. Reuse the original WORK observations, '
                       'narrow verdicts, wide reader, first-shot reconciliation and stop on refusal. '
                       'Count camera response, input hashing and reader but not disk, WORK, render or '
                       'narrow inference. Seal before structural scoring. No label, command or motion.',
                gates=old['gates'],authority=False,qualification=False,new_families=0)


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    files = {}
    models,selection = host.parameters()
    with base.ADAPTER.run.__globals__['channel']() as pipe:
        for name,inputs in base.frames():
            rows = {}
            for far in RANGES:
                lenses = [Response(setting,far) for setting in SETTINGS]
                with patch.object(host,'K',(*host.K[:3],far)):
                    rows[str(far)] = [base.series(pipe,lens,inputs,models,selection) for lens in lenses]
            path = OUT/(name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
            print('sealed',name,flush=True)
    require(start==registration(),'changed sources')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(tests,inputs,control):
    require(list(tests)==list(map(str,RANGES)) and len(inputs)==5,'incomplete settings')
    for far in RANGES:
        slots = tests[str(far)]
        require(len(slots)==len(SETTINGS),'incomplete settings')
        for config,seq in zip(SETTINGS,slots,strict=True):
            require(1<=len(seq)<=len(inputs),'bad sequence')
            lens = Response(config,far)
            for event,(tick,i,meta,wide,narrow,pair,digest,call) in zip(seq,inputs):
                require(event['stamp']==pair.stamp and event['narrow']==digest
                        and event['digest']==base.optics.fingerprint(lens.sample(wide,None))
                        and event['row']['tick']==tick and event['row']['epoch']==i,'wrong exposure')
    original = tests['0.3'][0]
    require(len(original)==1 and not original[0]['accepted'] and original[0]['row']['action']=='UNKNOWN'
            and original[0]['row']['reason']=='no_aperture'
            and original[0]['digest']==base.optics.fingerprint(inputs[0][3]),'native control changed')
    def trace(seq):
        return [(e['digest'],e['accepted'],e['row']['action'],e['row']['reason']) for e in seq]
    require(trace(tests['0.15'][0])==trace(control),'short range control changed')


def summary(items):
    require(len(items)==len(SETTINGS) and [v['setting'] for v in items]==SETTINGS,'missing response')
    return dict(calls=sum(v['calls'] for v in items),worst_ms=max(v['max_ms'] for v in items),
                late=sum(v['late'] for v in items),control=items[0]['refs'],
                most={k:max(v[k] for v in items) for k in ('refs','below','accurate','reached','clean')},
                counts=[sum(v['stages'][i]['n'] for v in items) for i in range(5)],
                eligible=[v['setting'] for v in items if v['passed']])


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
            and read(OUT/'start.json')==registration() and list(lock['files'])==[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'altered trial')
    data = {n:read(OUT/(n+'.json')) for n in rig.NAMES}
    for name,inputs in base.frames():
        verify(data[name],inputs,read(previous.OUT/(name+'.json'))['0.15'][0])
    labels = read(entry.INPUT/'scores.json')
    actual = {n:{(8,8,9):'PARTIAL',(9,9,9):'FULL'}[tuple(labels[n]['reviews'][-1]['state'])] for n in data}
    scores = {}
    for far in map(str,RANGES):
        scores[far] = [dict(previous.compare({n:d[far][i] for n,d in data.items()},actual),setting=setting)
                       for i,setting in enumerate(SETTINGS)]
    outcomes = {k:summary(v) for k,v in scores.items()}
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(lock=pin,scores=sha(OUT/'scores.json'),ranges=outcomes,
                                 new_families=0,authority=False,qualification=False))
    print(outcomes,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
