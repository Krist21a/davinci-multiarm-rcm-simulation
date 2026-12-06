"""Directed single-pass v3.4 exposure replay; no study labels on the optical pipe."""
from contextlib import contextmanager
from itertools import islice
import subprocess
from threading import Thread
import time
import traceback

import numpy as np

import s2c_preflight_v3 as old
import s2c_protocol_v3_5 as c
import run_stage2_s2c_closed_loop_v3_5 as runner
from render_twin_unprinted import make_stream_rgbd
from s2u3a_sensors_v1 import read_stream
from s2b_score import profile
from s2c_optical_fsm_v3_5 import SupportPolicy,consistent
from s2c_protocol_v3_5 import data


class Channel(old.Channel):
    def launch(self,mode):
        assert mode in ('ready','timing','pair')
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_preflight_worker_v3_5.py'),
            self.mem.name,mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def reader():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=reader,daemon=True).start();ack=self.receive(180)
        assert type(ack['pid']) is int and ack['pid']>0 and ack['ready'] is True and ack['mode']==mode and ack['synthetic_warmups']==5
        assert ack['legacy_comparator']==bool(ack['hit_pixel_audit'])==(mode=='pair')
        self.serial=0;return ack


channel=contextmanager(c.bind(old.channel.__wrapped__,Channel=Channel))


@contextmanager
def pipe():
    p=runner.Pipe(0)
    try:
        ack=p.start();assert ack['ready'] and ack['warmups']==5
        yield p
    finally:
        p.close()
        assert p.proc is not None and p.proc.poll()==0


def packet(g,hashes,i,f):
    n=f"ep{i}/sensor_{f['serial']:03d}.npz";p=c.prior.STORE/n
    assert hashes[n]==f['sensor_sha256']
    g.allowed.add(p)
    return np.load(c.checked(p,hashes[n]),allow_pickle=False)


def episode(g,hs,i):
    n=f'ep{i}/episode.json';p=c.prior.STORE/n;g.allowed.add(p)
    e=c.read(c.checked(p,hs[n]));assert e['job']==c.prior.matrix()[i] and e['attempt']==1
    return e


def timed(call,p,o,rgb,z,*,family=None):
    query=o if family is None else dict(observation=o,family=family)
    begin=time.perf_counter_ns();ack=call({'wake':True});after=time.perf_counter_ns()
    assert type(ack) is dict and set(ack)=={'awake'} and ack['awake'] is True
    t0=time.perf_counter_ns();p.image[:]=rgb;p.depth[:]=z
    reply=call(query);end=time.perf_counter_ns()
    assert (reply['epoch'],reply['tick'],reply['state'])==(o['epoch'],o['tick'],o['state'])
    elapsed=(end-t0)*1e-6;total=(end-begin)*1e-6
    worker=reply['wall_ms'];assert np.isfinite(worker) and worker>=0
    return dict(reply,wall_ms=elapsed,observer_wall_ms=worker,wake_ms=(after-begin)*1e-6,ready_to_reply_ms=total,
        action='timeout' if max(elapsed,total,worker)>200 else reply['action'])


def exposure(p,f,rgb,z,K,*,prior=None,offset=0):
    o=dict(state=f['state'],epoch=f['epoch'],tick=f['tick']+offset,reference=f['reference'],K=K.tolist(),R=f['R'],t=f['t'])
    if o['state']=='WORK':o['prior_mm']=prior
    r=timed(p.request,p,o,rgb,z)
    if o['reference']:
        if o['state']=='HOLD':
            ok=r['action']=='in_band' and (f['tag']!='loaded_ready' or r.get('staging') is not None)
        else:
            assert o['state']=='WORK' and f['tag']=='entrance_work_ref'
            ok=r['action']=='work' and all(r.get(k) is not None for k in ('tool','chart','view'))
        ack=p.request(dict(commit=ok,state=o['state'],tick=o['tick']))
        assert ack.get('committed') is ok
        r['committed']=ok
    return r


def ref(p,g,hs,i,f):
    assert f['reference'] and f['closed'] and f['attempt_at_pause']==1
    with packet(g,hs,i,f) as a:r=exposure(p,f,a['rgb'],a['depth'],a['K'])
    return dict(serial=f['serial'],sensor=f['sensor_sha256'],decision=r)


def hold(g,hs,result):
    rows=result['hold']=[]
    for i,serial in ((4,24),(9,27)):
        e=episode(g,hs,i);f=e['frames'][serial]
        assert f['state']=='HOLD' and f['closed'] and not f['reference'] and f['tag']=='support'
        assert e['support_steps']==[] and f['decision']['action']=='overstretch_veto'
        row=dict(episode=i,serial=serial,sensor=f['sensor_sha256'],refs=[],draws=[],passed=False);rows.append(row)
        with pipe() as p:
            for f0 in e['frames'][:2]:
                credential=ref(p,g,hs,i,f0);row['refs'].append(credential)
                if not credential['decision']['committed']:return False
            with packet(g,hs,i,f) as a:
                rgb,z,K,native=a['rgb'],a['depth'],a['K'],a['native_depth'];seed=f['rgbd_seed']
                _,check,_=make_stream_rgbd(rgb,native,K,e['job']['sigma_m'],seed)
                assert np.array_equal(check,z)
                inactive=SupportPolicy(f['epoch']);active=SupportPolicy(f['epoch'])
                active.updates=1;active.travel=.0003
                for offset in (0,1):
                    if offset:_,z,_=make_stream_rgbd(rgb,native,K,e['job']['sigma_m'],seed+offset)
                    r=exposure(p,f,rgb,z,K,offset=offset);args=(r,r['epoch'],r['tick'])
                    state,steps=inactive.consume(*args)
                    item=dict(noise_seed=seed+offset,source='sealed_shutter' if not offset else 'fixed_scene_next_noise',
                        decision=r,transition=state,commands=list(steps),passive_no_pull=inactive.passive_no_pull)
                    row['draws'].append(item)
                    if not offset:
                        block,cmd=active.consume(*args);item.update(active_transition=block,active_commands=list(cmd))
                        if not (block=='HOLD' and not cmd and r['action']=='overstretch_veto' and r['e_out_mm']<-.12):return False
                    if (steps or state!=('CONFIRM_SECOND_READ','COMPLETE')[offset] or not inactive.passive_no_pull or inactive.updates or
                        r['action'] not in ('in_band','overstretch_veto') or not (r['e_out_mm']<=.12 and 0<=r['MAD_out_mm']<=.15)):return False
            row['passed']=True
    return len(rows)==2


def anchors(g,hs,result):
    groups=result['alignment']=[]
    for i,first,last in ((6,23,33),(2,13,16)):
        e=episode(g,hs,i);frames=e['frames'];start=frames[first]['tick']
        event=next(x for x in reversed(e['events']) if x['kind']=='review' and x['tick']<start)
        source=next(f for f in frames if f['tick']==event['tick']);prior=event['primary_mm']
        assert source['state']=='READ' and source['closed'] and source['decision']['action']==event['status']=='BELOW_CERT' and not event['conflict']
        assert source['decision']['s_hat_mm']==prior and type(prior) is float and 0<=prior<8.5 and source['decision']['wall_ms']<=200
        assert not any(x['kind']=='grip' and not x['opened'] and event['tick']<=x['world_tick']<=frames[last]['tick'] for x in e['events'])
        group=dict(episode=i,review_tick=event['tick'],review_sensor=source['sensor_sha256'],prior_mm=prior,frames=[],passed=False);groups.append(group)
        prev=None;oldprev=None
        with pipe() as p:
            receipt=group['ref']=ref(p,g,hs,i,frames[2])
            if not receipt['decision']['committed']:return False
            for j in range(first,last+1):
                f=frames[j];assert f['tag']=='closed_alignment' and f['closed'] and f['state']=='WORK' and not f['reference']
                with packet(g,hs,i,f) as a:r=exposure(p,f,a['rgb'],a['depth'],a['K'],prior=prior)
                chart=r.get('chart');oldchart=f['decision'].get('chart')
                def jump(current,previous):
                    return (None if current is None or previous is None else
                        float(1000*(np.asarray(current['front'])-previous['front'])@np.asarray(previous['direction'])))
                delta=jump(chart,prev)
                valid=(r['action']=='work' and chart is not None and r.get('chart_route')=='certified_prior_state' and
                    chart['prefix_mm']==int(np.floor(prior+.5)) and r.get('chart_anchor_mm')==prior and (delta is None or abs(delta)<=.80))
                item=dict(serial=j,sensor=f['sensor_sha256'],decision=r,old_chart=oldchart,old_mm=f['decision'].get('mm'),
                    longitudinal_change_mm=delta,old_longitudinal_change_mm=jump(oldchart,oldprev),passed=bool(valid))
                group['frames'].append(item)
                if not valid:return False
                consistent(dict(r,tag=f['tag']),prior);prev,oldprev=chart,oldchart
        group['passed']=True
    return sum(len(g['frames']) for g in groups)==15


def cold(g,result):
    rows=result['cold_work']=[];stats=result['cold_profile']={}
    with channel('timing') as (p,_):
        for i,(m,manifest) in enumerate(islice(data.episodes(g,'D2_val'),20)):
            e=m['episode'];assert e['index']==i
            frames=m['frames'];curr=next(f for f in frames if f['role']=='work_closed_entrance')
            ref0=next(f for f in frames[:frames.index(curr)] if f['role']=='loaded_ref')
            row=dict(episode=i,manifest=manifest,frame=curr['name'],sensor=curr['sha256'],ref=ref0['sha256'],rgbd_seed=curr['rgbd_seed'])
            for k,f in enumerate((ref0,curr)):
                with data.packet(g,m,f) as a:
                    rgb,z,K=read_stream(a,'hd','stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                    o=dict(state='WORK',epoch=i,tick=2*i+k+1,reference=k==0,K=K.tolist(),R=a['hd_cam_R'].tolist(),t=a['hd_cam_t'].tolist(),prior_mm=None)
                if k:
                    t=time.perf_counter_ns();time.sleep(.800);row['idle_ms']=(time.perf_counter_ns()-t)*1e-6
                r=timed(p.ask,p,o,rgb,z,family='work')
                if k:row['decision']=r
                else:row['reference_action']=r['action']
            rows.append(row)
    assert len(rows)==20 and all(r['idle_ms']>=800 and r['decision']['raw_action']=='work' and
        np.isfinite(r['decision']['cuda_ms']) and r['decision']['cuda_ms']>0 and
        all(r['decision']['cuda_detail_ms'][k]>0 for k in ('detector','slit')) and 'kernel_ms' in r['decision'] for r in rows)
    stats.update({k:profile([r['decision'][k] for r in rows]) for k in ('cuda_ms','wall_ms','observer_wall_ms','wake_ms','ready_to_reply_ms')})
    stats['timeouts']=sum(r['decision']['action']=='timeout' for r in rows)
    return bool(stats['cuda_ms']['p95']<40 and stats['wall_ms']['p95']<=130)


def run():
    g=c.start('offline');c.require_smoke();plan=c.read(c.PLAN)
    assert c.historical()==plan['history'] and not any(p.exists() for p in (c.START,c.READY,c.PRE,c.STORE,c.PROTO))
    gates=dict.fromkeys(c.GATES);gates.update(frozen_assets=True,smoke=True,main_regression=old.green(c.REG),learning_regression=old.green(c.LEARN))
    assert gates['main_regression'] and gates['learning_regression']
    c.put(c.START,dict(plan=c.sha(c.PLAN),sources={c.key(p):c.sha(p) for p in c.SOURCES},native_binding=c.sha(c.NATIVE),
        regressions={c.key(p):c.sha(p) for p in (c.REG,c.COV,c.LEARN)}))
    hs=c.read(c.PARENT)['online_external_sha256'];result={}
    for name,check in (('passive_active_hold',lambda:hold(g,hs,result)),('alignment_prior',lambda:anchors(g,hs,result)),
                       ('sleep_wake_work',lambda:cold(g,result))):
        try:gates[name]=bool(check())
        except Exception as exc:
            result['error']=dict(gate=name,error=str(exc),traceback=traceback.format_exc());gates[name]=False
        if not gates[name]:break
    c.put(c.READY,result)
    c.put(c.PRE,dict(passed=all(x is True for x in gates.values()),gates=gates,started_sha256=c.sha(c.START),native=c.native(),
        evidence={c.key(p):c.sha(p) for p in (c.READY,c.SMOKE)},directed=result))
    print(gates,result.get('error',''),flush=True)


if __name__=='__main__':run()
