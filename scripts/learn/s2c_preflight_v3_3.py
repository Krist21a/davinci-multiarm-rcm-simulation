"""Directed seed check and two independent complete HD calibration passes; no simulation."""
from contextlib import contextmanager
import os
import subprocess
import sys
from threading import Thread
import traceback
from types import SimpleNamespace

import numpy as np

import s2c_preflight_v3 as v3
import s2c_protocol_v3_3 as c


class Channel(v3.Channel):
    def launch(self,mode):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_preflight_worker_v3_3.py'),
            self.mem.name,mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def reader():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=reader,daemon=True).start()
        ack=self.receive(180)
        expected='pair' if mode=='directed' else mode
        assert type(ack['pid']) is int and ack['pid']>0
        assert {k:v for k,v in ack.items() if k not in ('pid','hit_pixel_audit')}==dict(ready=True,mode=expected,
            legacy_comparator=expected=='pair',synthetic_warmups=5)
        assert bool(ack['hit_pixel_audit'])==(expected=='pair')
        self.serial=0;return ack


channel=contextmanager(c.bind(v3.channel.__wrapped__,Channel=Channel))
frame_pairs=c.bind(v3.frame_pairs,c=c)
timing=c.bind(v3.timing,c=c,channel=channel,frame_pairs=frame_pairs)
paired=c.bind(v3.paired,c=c,channel=channel,frame_pairs=frame_pairs)


def four():
    g=c.start('offline');c.require_smoke()
    assert set(c.OUT.iterdir())=={c.SMOKE} and not any(p.exists() for p in (c.PLAN,c.START,c.PROTO,c.STORE))
    s=g.resolve('D2_cal')
    pins=c.read(c.checked(c.D/'delivery_manifest.json',c.data.PINS[c.D/'delivery_manifest.json']))['sha256']
    rows=[]
    with channel('directed') as (p,ack):
        for i,n in c.CASES:
            path=c.D/s/f'ep{i:05d}.json';g.allowed.add(path)
            m=c.read(c.checked(path,pins[c.key(path)]));e=m['episode']
            assert e['split']==s and e['index']==i and m['outcome']=='complete'
            f,=[f for f in m['frames'] if f['name']==f'frame_{n:03d}.npz']
            with c.data.packet(g,m,f) as a:
                rgb,z,k=v3.read_stream(a,'hd','stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                R,t=a['hd_cam_R'],a['hd_cam_t']
            p.serial+=1;p.image[:]=rgb;p.depth[:]=z
            obj=dict(state='WORK',reference=False,tick=p.serial,epoch=p.serial,K=np.asarray(k,float).tolist(),R=R.tolist(),t=t.tolist())
            r=p.ask(dict(observation=obj,family='work'))
            assert (r['state'],r['tick'],r['epoch'])==('WORK',p.serial,p.serial)
            seeds=r['seeds'];old,new=r['old'],r['new']
            rows.append(dict(r,episode=i,frame=f['name'],sha256=f['sha256'],manifest=pins[c.key(path)],
                lost=sum(x['frozen_solution'] and not x['new_solution'] for x in seeds),
                fallback_disagreements=sum(x['fallback'] and not x['identical_to_frozen'] for x in seeds),
                tcp_delta_mm=float(np.linalg.norm(np.subtract(old['tcp'],new['tcp']))*1000) if new['accepted'] and old['accepted'] else None))
    ok=len(rows)==4 and all(r['seeds'] and any(s['frozen_solution'] for s in r['seeds']) and not r['lost'] and
        not r['fallback_disagreements'] for r in rows)
    c.put(c.EDGE,dict(passed=ok,rows=rows,ack=ack,smoke_sha256=c.sha(c.SMOKE)))
    if not ok:raise RuntimeError('four-frame frozen seed preservation gate; no formal lock')
    return ok


def fallback(time):
    fs=[f for e in time['episodes'] for f in e['frames']]
    ks=[f['kernel_ms'] for f in fs if f.get('kernel_ms') is not None]
    assert all(type(k['refine_fallback_calls']) is int and 0<=k['refine_fallback_calls']<=k['refine_calls'] for k in ks)
    total=sum(k['refine_calls'] for k in ks);count=sum(k['refine_fallback_calls'] for k in ks)
    return dict(refine_fallback_calls=count,refine_calls=total,fraction=count/total if total else None,
        frames_with_fallback=sum(k['refine_fallback_calls']>0 for k in ks),frames_with_stats=len(ks),total_frames=len(fs))


def run():
    g=c.start('offline');c.prereqs()
    plan=c.read(c.PLAN);assert plan['history']==c.historical() and plan['smoke_sha256']==c.sha(c.SMOKE)
    assert not any(p.exists() for p in (c.START,c.PRE,c.PROTO,c.STORE))
    rg={k:v3.green(p) for k,p in (('main_regression',c.REG),('learning_regression',c.LEARN))}
    tests=c.read(c.LEARN)['tests']
    names=[t for t in tests if t.startswith('test_stage2_s2c_v3_3.')]
    assert [t for t in tests if t.startswith('test_stage2_s2c_v3_2.')]==c.read(c.prior.START)['learning_v3_2_tests']
    assert names and all(rg.values())
    c.put(c.START,dict(plan=c.sha(c.PLAN),smoke_sha256=c.sha(c.SMOKE),sources={c.key(p):c.sha(p) for p in c.SOURCES},
        native_binding=c.sha(c.NATIVE),regressions={c.key(p):c.sha(p) for p in (c.REG,c.LEARN,c.COV)},learning_v3_3_tests=names,
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}))
    gates=dict.fromkeys(c.GATES);gates.update(rg)
    results={}
    try:
        checked_four=c.read(c.checked(c.EDGE,plan['preliminary']['evidence']))
        assert checked_four['passed'] is True
        gates['four_frame_seeds']=checked_four['passed']
        ready_io=SimpleNamespace(**(vars(c)|{'PARENT':c.v2.PARENT}))
        with channel('ready') as (p,_):c.bind(v3.base.ready_predictions,c=ready_io)(g,p)
        timing(g);paired(g)
        ready=c.bind(v3.base.ready_score,c=ready_io)(g)
        time,pair=c.read(c.TIME),c.read(c.PAIR);base,tm,eq,fg=v3.metrics(time,pair)
        assert len(time['episodes'])==len(pair['episodes'])==80
        tm['seed_fallback']=fallback(time)
        assert tm['seed_fallback']['frames_with_stats']==1405 and tm['seed_fallback']['refine_calls']>0
        audit=pair['mode']['hit_pixel_audit']
        hits_ok=len(audit)==3 and all(z['visible_pixels']>=10 and not z['disagreements'] and z['refused_batches']<z['calls'] and max(z[k] for k in
            ('local_max_abs_m','side_max_abs','depth_max_abs_m'))<=1e-12 for z in audit)
        gates.update(base,ready_staging=ready['passed'],synthetic_numerics_and_parallax=hits_ok and rg['learning_regression'])
        results=dict(timing=tm,equivalence=eq,foreground=fg,ready=ready,meets_fallback_ceiling_14=eq['new_fallback']<=14,
            processes=[time['mode'],pair['mode']])
    except Exception as exc:
        results.update(failure=str(exc),diagnostic=traceback.format_exc())
    assert set(gates)==set(c.GATES)
    c.put(c.PRE,dict(results,passed=all(v is True for v in gates.values()) and 'failure' not in results,gates=gates,
        numerical_tests=names,precision=plan['precision'],started_sha256=c.sha(c.START),native=c.native(),live_attempts=0,
        evidence={c.key(p):c.sha(p) for p in (c.SMOKE,c.EDGE,c.TIME,c.PAIR,c.READY) if p.is_file()}))
    print('v3.3 preflight',gates,results.get('failure',''),flush=True)


if __name__=='__main__':{'four':four,'full':run}[sys.argv[1]]()
