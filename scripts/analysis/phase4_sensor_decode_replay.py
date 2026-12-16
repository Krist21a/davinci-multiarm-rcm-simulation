"""Matched host decoding costs after transport, using sealed pixels as test vectors only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_role_stream as live
from run_phase4_role_stream import ROOT,DATA,HOME,SLOTS,sha,read,emit,check,packet,first,camera
import phase4_sensor_decode as direct

ID = 'phase4_sensor_decode_v1'
OUT = DATA/ID
PRIOR = HOME/live.ID
PIN = 'bd32976c1b101a662cd5c66a0d52b5e580517e10b7e21b328270e28e8553ad1b'
VIEWS = dict(camera.VIEWS,work=first.window.VIEW)
MODES = ('ordinary','borrowed')


def schedule():
    order = live.old.control.ORDER
    lock = read(PRIOR/'lock.json')
    return [(n,role,key) for n in SLOTS for t in order for role,key in [
            ('work',n+'/'+t+'.npz'),
            *((kind,n+f'/sweep/{index:02}_{tag}_{kind}.npz') for tag,index,kind in camera.KEYS if tag==t)]
            if key in lock]


def registration():
    folder = PRIOR/'observer'
    s = read(folder/'summary.json')
    start = read(folder/'start.json')
    motion = read(PRIOR/'audit/summary.json')
    files = [PRIOR/'registration.json',PRIOR/'lock.json',PRIOR/'audit/summary.json',PRIOR/'audit/scores.json',
             *(folder/(k+'.json') for k in ('start','lock','scores','summary'))]
    check(sha(folder/'summary.json')==PIN and s['lock']==sha(folder/'lock.json')
          and s['scores']==sha(folder/'scores.json') and read(folder/'lock.json')['start']==sha(folder/'start.json')
          and s['motion']==sha(PRIOR/'audit/summary.json') and motion['scores']==sha(PRIOR/'audit/scores.json')
          and start['registration']==sha(PRIOR/'registration.json')
          and motion['lock']==start['lock']==sha(PRIOR/'lock.json')
          and all(sha(live.OUT/f.relative_to(PRIOR))==sha(f) for f in files)
          and motion['shots']==32 and s['matched']==28 and s['matched_pairs']==4 and not s['passed'],
          'changed baseline')
    items = schedule()
    check(len(items)==len(set(k for n,r,k in items))==68
          and [sum(r==v for n,r,k in items) for v in ('work','wide','narrow')]==[32,32,4],
          'missing image')
    paths = [Path(__file__),Path(direct.__file__),Path(packet.__file__),Path(first.host.__file__),
             Path(direct.local.__file__),*files]
    sources = dict(start['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed camera or host')
    return dict(id=ID,sources=sources,prior=PIN,lock=start['lock'],items=[list(q) for q in items],
                methods=list(MODES),slots=SLOTS,
                design='All 68 available recorded WORK and auxiliary images including the rejected one. '
                       'Reverse the rows of the already noisy mapped sensor test vectors, apply another '
                       'identical deterministic float32 draw to both decoders keyed only by shape and '
                       'test ordinal. These are CPU fixtures, never observations, retries or evidence '
                       'for a motion decision. Alternate method order separately per size. Time page '
                       'receipt to owned read-only packet including checks and SHA-256. Cold inputs '
                       'included. Exclude simulated page filling, noise generation and worker startup '
                       'from both timers. Compare to the same original pipeline including concurrent RGB '
                       'normalization. Require both outputs identical to a third canonical decode.',
                gates='Exact RGB, float32 depth including invalid zeros, boolean validity, byte digest '
                      'for all 136 decodes. Require a strictly positive paired median saving for each '
                      'of WORK, wide and narrow. No inference, live acquisition or deadline claim.')


class Draw:
    def __init__(self,values):
        self.data,self.used = values.copy(),False

    def standard_normal(self,shape,dtype):
        check(not self.used and self.data.shape==shape and self.data.dtype==dtype,'invalid draw')
        self.used = True
        return self.data


def original(pool,role,raw,draw):
    if role=='work':
        return first.host.convert(pool,raw,draw)
    a = pool.submit(camera.prefix,role,raw[0])
    _,z,valid = packet.sensor_arrays(role,*raw,draw)
    z,valid = first.host.readonly(z),first.host.readonly(valid)
    return a,z,valid,pool.submit(first.host.suffix,a,z,valid)


def matched(pool,role,arr,noise,order):
    w,h,_ = VIEWS[role]
    raw = tuple(a[::-1].tobytes() for a in arr[:2])
    check(len(raw[0])==3*w*h and len(raw[1])==4*w*h,'wrong fixture')
    standard = packet.packet(role,packet.sensor_arrays(role,*raw,Draw(noise)))
    digest = live.sensor.optics.fingerprint(standard)
    result = {}
    with patch.object(direct.local,'SIZES',((w,h),)):
        page = direct.Borrowed(w,h)
    try:
        for mode in order:
            key,nonce = page.request()
            view = page.mapping.buf
            split = 64+3*h*w
            view[64:split],view[split:64+7*h*w] = raw
            view[:64] = (nonce+key).encode('ascii')
            draw = Draw(noise)
            start = perf_counter_ns()
            if mode=='ordinary':
                payload = direct.local.Buffer.receive(page)
                borrowed = perf_counter_ns()
                conversion = original(pool,role,payload,draw)
            else:
                payload = page.receive()
                borrowed = perf_counter_ns()
                conversion = direct.convert(pool,role,payload,draw)
            formed = perf_counter_ns()
            arrays,token = direct.finish(role,conversion)
            if mode=='borrowed':
                page.release(payload)
            end = perf_counter_ns()
            check(draw.used and min(borrowed-start,formed-borrowed,end-formed)>0,'missing interval')
            view[64] ^= 1
            view[split] ^= 1
            same = all(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
                       for x,y in zip(arrays,standard,strict=True))
            result[mode] = dict(ns=[borrowed-start,formed-borrowed,end-formed],token=token,
                                same=same and token==digest==live.sensor.optics.fingerprint(arrays))
            del conversion,arrays,payload
    finally:
        page.close()
    return dict(role=role,digest=digest,results=result)


def acquire():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    counts = dict.fromkeys(VIEWS,0)
    files = {}
    lock = read(PRIOR/'lock.json')
    with patch.dict(packet.VIEWS,VIEWS),ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda:None).result()
        for n in SLOTS:
            data = {}
            for i,(name,role,key) in enumerate(plan['items']):
                if n!=name:
                    continue
                path = live.OUT/key
                check(sha(path)==lock[key],'changed test vector')
                with np.load(path,allow_pickle=False) as f:
                    check(f.files==['rgb','depth','valid'],'wrong fields')
                    a = packet.packet(role,tuple(f[k] for k in f.files))
                noise = np.random.default_rng([0xC0DEC,i,*a[1].shape]).standard_normal(a[1].shape,dtype=np.float32)
                data[key] = matched(pool,role,a,noise,MODES[::1 if counts[role]%2==0 else -1])
                counts[role] += 1
            path = OUT/(n+'.json')
            emit(path,data)
            files[path.name] = sha(path)
    check(registration()==plan,'changed during comparison')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(data):
    items = schedule()
    check(list(data)==[k for _,_,k in items],'wrong denominator')
    groups = {}
    for role in VIEWS:
        group = [data[k] for n,r,k in items if r==role]
        times = {k:[] for k in MODES}
        exact = 0
        for i,row in enumerate(group):
            check(row['role']==role and len(row['digest'])==64
                  and list(row['results'])==list(MODES[::1 if i%2==0 else -1]),'wrong pairing')
            for k,rec in row['results'].items():
                check(type(rec['same']) is bool and len(rec['ns'])==3
                      and all(type(x) is int and x>0 for x in rec['ns']),'invalid receipt')
                exact += rec['same'] and rec['token']==row['digest']
                times[k].append(sum(rec['ns'])*1.e-6)
        deltas = [a-b for a,b in zip(*times.values(),strict=True)]
        groups[role] = dict(pairs=len(group),exact=exact,faster=sum(d>0. for d in deltas),
                            median_gain_ms=median(deltas),median_ms={k:median(v) for k,v in times.items()},
                            maximum_ms={k:max(v) for k,v in times.items()})
    return dict(groups=groups,passed=all(g['exact']==2*g['pairs'] and g['median_gain_ms']>0.
                                        for g in groups.values()),online=False,authority=False,
                qualification=False,new_families=0)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in SLOTS]
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'unsealed comparison')
    data = {}
    for n in SLOTS:
        cases = read(OUT/(n+'.json'))
        check(list(cases)==[k for name,r,k in schedule() if name==n],'wrong case')
        data.update(cases)
    stats = summarize(data)
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
