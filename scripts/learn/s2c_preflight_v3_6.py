"""Single-pass sealed shutter replays; measured optics separate from counterfactual FK."""
from contextlib import contextmanager
from itertools import islice
import subprocess
from threading import Thread
from types import SimpleNamespace
import math
import copy
import time
import traceback

import numpy as np

import s2c_preflight_v3 as old
import s2c_protocol_v3_6 as c
import run_stage2_s2c_closed_loop_v3_6 as runner
from render_twin_unprinted import make_stream_rgbd
from s2u3a_sensors_v1 import read_stream
from s2b_score import profile
from s2c_optical_fsm_v3_6 import SupportPolicy,consistent,read_work,sweep_room,advance_amount,review_status,CERTIFIED_ROUTES
from s2c_preflight_v3_4 import calibration
from s2c_protocol_v3_6 import data


class Channel(old.Channel):
    def launch(self,mode):
        assert mode in ('ready','timing','pair')
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_preflight_worker_v3_6.py'),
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


def packet(g,hashes,i,f,version=None):
    n=f"ep{i}/sensor_{f['serial']:03d}.npz";p=(version or c.prior).STORE/n
    assert hashes[n]==f['sensor_sha256']
    g.allowed.add(p)
    return np.load(c.checked(p,hashes[n]),allow_pickle=False)


def episode(g,hs,i,version=None):
    version=version or c.prior
    n=f'ep{i}/episode.json';p=version.STORE/n;g.allowed.add(p)
    e=c.read(c.checked(p,hs[n]));assert e['job']==version.matrix()[i] and e['attempt']==1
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


def exposure(p,f,rgb,z,K,*,prior=None,offset=0,secondary=None):
    o=dict(state=f['state'],epoch=f['epoch'],tick=f['tick']+offset,reference=f['reference'],K=K.tolist(),R=f['R'],t=f['t'])
    if o['state']=='WORK':o.update(prior_mm=prior,tag=f['tag'],closed=f['closed'])
    r=timed(p.request,p,o,rgb,z)
    if o['reference']:
        if o['state']=='HOLD':
            ok=r['action']=='in_band' and (f['tag']!='loaded_ready' or r.get('staging') is not None)
        elif o['state']=='READ':
            ok=f['tag']=='review_ref' and r['action']=='UNCUT' and secondary is not None and abs(secondary)<=.80
        else:
            assert o['state']=='WORK' and f['tag']=='entrance_work_ref'
            ok=r['action']=='work' and all(r.get(k) is not None for k in ('tool','chart','view'))
        ack=p.request(dict(commit=ok,state=o['state'],tick=o['tick']))
        assert ack.get('committed') is ok
        r['committed']=ok
    return r


def ref(p,g,hs,i,f,version=None):
    assert f['reference'] and f['closed'] and f['attempt_at_pause']==1
    with packet(g,hs,i,f,version) as a:r=exposure(p,f,a['rgb'],a['depth'],a['K'])
    return dict(serial=f['serial'],sensor=f['sensor_sha256'],decision=r)


def replay(p,g,hs,i,f,prior=None,secondary=None):
    with packet(g,hs,i,f) as a:
        out=exposure(p,f,a['rgb'],a['depth'],a['K'],prior=prior,secondary=secondary)
    return dict(out,tag=f['tag'],closed=f['closed'],reference=f['reference'],attempt_at_pause=f['attempt_at_pause'],
        retry_cause=f['retry_cause'],serial=f['serial'],sensor=f['sensor_sha256'])


def bound_prior(e,f):
    evt=next(x for x in reversed(e['events']) if x['kind']=='review' and x['tick']<f['tick'])
    src=next(w for w in e['frames'] if w['tick']==evt['tick'])
    assert src['closed'] and src['state']=='READ' and src['decision']['action']==evt['status'] in ('UNCUT','BELOW_CERT')
    assert not evt['conflict'] and src['decision']['ready_to_reply_ms']<=200 and not any(
        x['kind']=='grip' and x['opened'] is False and evt['tick']<=x['world_tick']<=f['tick'] for x in e['events'])
    mm=0. if evt['status']=='UNCUT' else src['decision']['s_hat_mm']
    assert evt['primary_mm']==mm and np.isfinite(mm)
    return float(mm)


def angle(a,b):
    return float(np.rad2deg(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))


def first_bites(g,hs,result):
    model,limits=calibration();blades=model.blade_local()
    rows=result['first_bites']=[]
    for i in range(10):
        e=episode(g,hs,i);fs=e['frames'];fopen=next(f for f in fs if f['tag']=='open_closure_gate')
        fclosed=next(f for f in reversed(fs[:fopen['serial']]) if f['tag']=='closed_alignment')
        histc,histo=(f['decision'].get('chart') for f in (fclosed,fopen))
        row=dict(episode=i,old_opening_delta_deg=angle(histc['opening'],histo['opening']) if histc and histo else None,passed=False)
        rows.append(row);assert bound_prior(e,fclosed)==bound_prior(e,fopen)==0.
        with pipe() as p:
            row['reference']=ref(p,g,hs,i,fs[2])
            if not row['reference']['decision']['committed']:continue
            a=row['closed']=replay(p,g,hs,i,fclosed,0.);b=row['open']=replay(p,g,hs,i,fopen,0.)
        if not all(z['action']=='work' and z.get('tool') and z.get('chart') and z.get('chart_anchor_mm')==0.
                   and z.get('chart_route') in CERTIFIED_ROUTES for z in (a,b)):continue
        try:
            consistent(a,0.);consistent(b,0.)
            _,_,_,d,op,front,aim,limit=read_work(a)
            _,_,_,d2,op2,front2,_,limit2=read_work(b)
            row['opening_delta_deg']=angle(op,op2)
            q0=next(m['q'] for m in reversed(e['events']) if m['kind']=='tool_move' and m['closed'] and m['world_tick']<=a['tick'])
            cq=runner.solve_inplane(model.pose,q0,limits,front-.001*d,d,op)
            fk=model.pose(cq['q']);tip,jaw,hinge=fk[:,3],fk[:,2],fk[:,0]
            room=sweep_room(blades,tip,jaw,hinge,d,limit);amount=advance_amount(0.,tip,d,aim,room)
            if amount<.0002:raise runner.Stop('bounded first stroke below minimum')
            oq=runner.solve_inplane(model.pose,cq['q'],limits,tip+amount*d,jaw,hinge)
            fk=model.pose(oq['q']);tip,jaw,hinge=fk[:,3],fk[:,2],fk[:,0]
            room2=sweep_room(blades,tip,jaw,hinge,d2,limit2);lateral=float(np.linalg.norm(np.cross(front2-tip,d2)))
            roll=abs(float(hinge@op2));outplane=abs(float(jaw@op2));point=float(jaw@d2)
            row.update(q_seed=q0,q_closed=cq['q'].tolist(),q_open=oq['q'].tolist(),open_reserve_deg=oq['reserve_deg'],
                closed_reserve_deg=cq['reserve_deg'],amount_mm=1000*amount,hinge_opening_abs=roll,jaw_opening_abs=outplane,
                jaw_direction=point,lateral_mm=1000*lateral,sweep_room_mm=1000*room2,
                passed=bool(row['opening_delta_deg']<=3.5 and roll>=math.cos(math.radians(5)) and
                    outplane<=math.sin(math.radians(5)) and point>=math.cos(math.radians(15)) and room2>=0 and lateral<=.0015))
        except runner.Stop as exc:row['veto']=str(exc)
    return len(rows)==10 and all(x['passed'] for x in rows)


def hold(g,hs,result):
    e=episode(g,hs,1);fs=e['frames'];row=result['per_hold']=dict(refs=[],active=[],passive=[])
    with pipe() as p:
        for f in fs[:2]:
            r=ref(p,g,hs,1,f);row['refs'].append(r)
            if not r['decision']['committed']:return False
        pol=SupportPolicy(fs[17]['epoch']);active_check=None
        for j,expected in zip(range(17,22),['RECOVER_TENSION']*3+['CONFIRM_SECOND_READ','COMPLETE'],strict=True):
            f=fs[j];assert f['tag']=='support' and f['closed']
            r=replay(p,g,hs,1,f)
            if pol.active_latched:pol.epoch=r['epoch']
            state,steps=pol.consume(r,r['epoch'],r['tick'])
            historical=next(x for x in e['events'] if x['kind']=='support' and x['tick']==r['tick'])
            row['active'].append(dict(decision=r,transition=state,micro_m=list(steps),updates=pol.updates,travel=pol.travel))
            if (r['action']!=f['decision']['action'] or state!=expected or state!=historical['transition'] or
                not np.allclose(steps,historical['micro_m'],rtol=0,atol=1e-12) or pol.passive_no_pull):return False
            if j==19:active_check=copy.deepcopy(pol)
        assert active_check.active_latched and not active_check.stopped and pol.updates==3 and pol.travel<=.0015+1e-15
        f=fs[28];assert f['tag']=='support' and f['decision']['action']=='overstretch_veto' and f['closed'] and sum(
            x['kind']=='grip' and x['opened'] is False and fs[21]['tick']<x['world_tick']<=f['tick'] for x in e['events'])==1
        new=SupportPolicy(f['epoch']);new.updates=pol.updates;new.travel=pol.travel
        with packet(g,hs,1,f) as a:
            rgb,native,K=a['rgb'],a['native_depth'],a['K']
            for offset in (0,1):
                seed=f['rgbd_seed']+offset;_,z,_=make_stream_rgbd(rgb,native,K,e['job']['sigma_m'],seed)
                if not offset:assert np.array_equal(z,a['depth'])
                r=exposure(p,f,rgb,z,K,offset=offset)
                if not offset:
                    active_check.epoch=r['epoch'];veto,cmd=active_check.consume(r,r['epoch'],r['tick'])
                    row['active_counterfactual']=dict(transition=veto,steps=list(cmd),stopped=active_check.stopped)
                    if not (r['action']=='overstretch_veto' and veto=='HOLD' and not cmd and active_check.stopped):return False
                state,cmd=new.consume(r,r['epoch'],r['tick'])
                row['passive'].append(dict(noise_seed=seed,decision=r,transition=state,commands=list(cmd),passive_no_pull=new.passive_no_pull))
                if state!=('CONFIRM_SECOND_READ','COMPLETE')[offset] or cmd or not new.passive_no_pull:return False
    return new.updates==pol.updates==3 and new.travel==pol.travel


def station_review(r,f,evt,closures):
    # Same station methods as live, but no simulator or moving capability. Testing
    # withdrawal refusal must not depend on a missing actuator in this harness.
    st=object.__new__(runner.Station);q=np.zeros(6);st.joints=lambda:q.copy();st.ready=q.copy()
    st.epoch=r['epoch'];st.w=SimpleNamespace(ticks=r['tick']);st.events=[];st._accepted_reviews={}
    st.p=SimpleNamespace(closures=closures,closed=lambda:True,report=dict(entrance_q=q.tolist()),stationary=lambda:True)
    st.last=r;st.closed_work_count=1;st.review_prior=st.review_prior_cut=None
    st.review_work=dict(index=1,closures=closures,tag=evt['bound_work_tag'],tick=evt['bound_work_tick'],mm=evt['work_mm'],joints=q.tolist())
    st.post_bite_mm=evt.get('post_bite_mm');st.post_bite_cut=closures
    pri,sec,conflict,_=st._read_scalars(r);status,down=review_status(r,conflict)
    st.event('review',tick=r['tick'],status=status,conflict=conflict,primary_mm=pri,work_mm=sec,post_bite_mm=st.post_bite_mm,
        interval_mm=r.get('interval_mm'),reshoot_target_downgraded=down)
    assert st.events[-1]['status']==status
    return st,status,down


def terminal(g,hs,result):
    model,_=calibration();rows=result['fourth_strokes']=[];reviews=result['single_shot']=[]
    for i,j in ((2,32),(5,29),(6,30),(9,33)):
        e=episode(g,hs,i);fs=e['frames'];f=fs[j];prior=bound_prior(e,f)
        assert f['tag']=='closed_alignment' and sum(x['kind']=='grip' and x['opened'] is False and x['world_tick']<=f['tick'] for x in e['events'])==3
        with pipe() as p:
            ref0=ref(p,g,hs,i,fs[2]);assert ref0['decision']['committed']
            r=replay(p,g,hs,i,f,prior)
        row=dict(episode=i,serial=j,prior_mm=prior,reference=ref0,decision=r);rows.append(row)
        consistent(r,prior);tip,jaw,hinge,d,_,_,aim,limit=read_work(r)
        room=sweep_room(model.blade_local(),tip,jaw,hinge,d,limit);a=advance_amount(prior,tip,d,aim,room)
        row.update(amount_mm=1000*a,room_minus_amount_mm=1000*(room-a),passed=bool(a>=.00095 and room-a>=.00015))
    if not all(x['passed'] for x in rows):return False
    # Historical direct WORK scalar and stationary bindings are optical only.
    for i,wanted in ((9,(12,13,39,40,41)),(1,(3,4)),(3,(3,4)),(2,(38,)),(6,(36,))):
        e=episode(g,hs,i);fs=e['frames']
        with pipe() as p:
            committed=False
            for f in fs:
                if f['state']!='READ' or not(f['tag']=='review_ref' or f['serial'] in wanted):continue
                evt=next(x for x in e['events'] if x['kind']=='review' and x['tick']==f['tick'])
                assert f['reference'] or committed
                r=replay(p,g,hs,i,f,secondary=evt['work_mm'])
                if f['reference']:committed=r['committed']
                nc=sum(x['kind']=='grip' and x['opened'] is False and x['world_tick']<=f['tick'] for x in e['events'])
                st,status,down=station_review(r,f,evt,nc)
                eligible=bool(status=='UNKNOWN' and r['action']=='UNKNOWN' and not evt['conflict'] and
                    runner.read_retry_band(f['reference'],f['tag'],r.get('s_hat_mm')) and f['attempt_at_pause']<3)
                item=dict(episode=i,serial=f['serial'],reference=f['reference'],decision=r,effective=status,reshoot_target_downgraded=down,
                    read_unknown_retry_eligible=eligible)
                reviews.append(item)
                if r['action']!=f['decision']['action']:return False
                if i==9 and f['serial'] in (39,40,41):
                    if f['serial']==41:
                        if not (r['action']=='TARGET_CERT' and down and status=='UNKNOWN'):return False
                        try:st.withdrawal(st.ready)
                        except runner.drv.MotionVeto:item['withdrawal_refused']=True
                        else:return False
                    elif not (r['s_hat_mm']>=8.5 and status=='UNKNOWN' and not eligible):return False
                elif f['serial'] in wanted:
                    if status!=evt['status'] or down or (status=='UNKNOWN' and not eligible):return False
    # Only now join the independently scored sealed edge receipts. No label,
    # episode identity or partial-edge information enters a worker or station.
    summary=c.prior.OUT/'s2c_summary.json';manifest=c.read(c.PARENT)
    scored=c.read(c.checked(summary,manifest['sha256'][c.key(summary)]))['trajectories']
    for x in reviews:
        i,j=x['episode'],x['serial'];side=scored[i]['decisions'][j]
        assert scored[i]['job']==c.prior.matrix()[i] and side['sensor_sha256']==x['decision']['sensor']
        x['truth_prefix_mm']=side['truth_prefix_mm']
    targets=[x for x in reviews if x['effective']=='TARGET_CERT']
    neg=[x for x in reviews if x['truth_prefix_mm']<=8]
    result['directed_G3']=dict(negative_frames=len(neg),target_frames=sum(x['truth_prefix_mm'] in (9,10) for x in reviews),
        false_targets=sum(x['effective']=='TARGET_CERT' for x in neg),effective_targets=len(targets),
        counterfactual_only=[[9,40],[9,41]])
    return ([(x['episode'],x['serial']) for x in targets]==[(2,38),(6,36)] and all(x['truth_prefix_mm'] in (9,10) for x in targets)
        and all(x['truth_prefix_mm']==8 for x in reviews if x['episode']==9 and x['serial'] in (39,40,41)))


def anchors(g,result):
    version=c.prior.prior
    hs=c.read(c.checked(c.prior.PARENT,c.prior.PARENT_SHA))['online_external_sha256']
    groups=result['alignment']=[]
    for i,first,last in ((6,23,33),(2,13,16)):
        e=episode(g,hs,i,version);frames=e['frames'];start=frames[first]['tick']
        event=next(x for x in reversed(e['events']) if x['kind']=='review' and x['tick']<start)
        source=next(f for f in frames if f['tick']==event['tick']);prior=event['primary_mm']
        assert source['state']=='READ' and source['closed'] and source['decision']['action']==event['status']=='BELOW_CERT' and not event['conflict']
        assert source['decision']['s_hat_mm']==prior and type(prior) is float and 0<=prior<8.5 and source['decision']['wall_ms']<=200
        assert not any(x['kind']=='grip' and not x['opened'] and event['tick']<=x['world_tick']<=frames[last]['tick'] for x in e['events'])
        group=dict(episode=i,review_tick=event['tick'],review_sensor=source['sensor_sha256'],prior_mm=prior,frames=[],passed=False);groups.append(group)
        prev=None;oldprev=None
        with pipe() as p:
            receipt=group['ref']=ref(p,g,hs,i,frames[2],version)
            if not receipt['decision']['committed']:return False
            for j in range(first,last+1):
                f=frames[j];assert f['tag']=='closed_alignment' and f['closed'] and f['state']=='WORK' and not f['reference']
                with packet(g,hs,i,f,version) as a:r=exposure(p,f,a['rgb'],a['depth'],a['K'],prior=prior)
                chart=r.get('chart');oldchart=f['decision'].get('chart')
                def jump(current,previous):
                    return (None if current is None or previous is None else
                        float(1000*(np.asarray(current['front'])-previous['front'])@np.asarray(previous['direction'])))
                delta=jump(chart,prev)
                valid=(r['action']=='work' and chart is not None and r.get('chart_route') in CERTIFIED_ROUTES and
                    chart['prefix_mm']==int(np.floor(prior+.5)) and r.get('chart_anchor_mm')==prior and (delta is None or abs(delta)<=.80))
                item=dict(serial=j,sensor=f['sensor_sha256'],decision=r,old_chart=oldchart,old_mm=f['decision'].get('mm'),
                    longitudinal_change_mm=delta,old_longitudinal_change_mm=jump(oldchart,oldprev),passed=bool(valid))
                group['frames'].append(item)
                if not valid:return False
                consistent(dict(r,tag=f['tag'],closed=f['closed']),prior);prev,oldprev=chart,oldchart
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
                    o=dict(state='WORK',epoch=i,tick=2*i+k+1,reference=k==0,K=K.tolist(),R=a['hd_cam_R'].tolist(),t=a['hd_cam_t'].tolist(),prior_mm=None,
                        closed=True,tag='work_entrance' if k else 'entrance_work_ref')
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
    return bool(stats['cuda_ms']['p95']<40 and stats['wall_ms']['p95']<=130 and stats['timeouts']==0)


def run():
    g=c.start('offline');c.require_smoke();plan=c.read(c.PLAN)
    assert c.historical()==plan['history'] and not any(p.exists() for p in (c.START,c.READY,c.PRE,c.STORE,c.PROTO))
    gates=dict.fromkeys(c.GATES);gates.update(frozen_assets=True,smoke=True,main_regression=old.green(c.REG),learning_regression=old.green(c.LEARN))
    assert gates['main_regression'] and gates['learning_regression']
    c.put(c.START,dict(plan=c.sha(c.PLAN),sources={c.key(p):c.sha(p) for p in c.SOURCES},native_binding=c.sha(c.NATIVE),
        regressions={c.key(p):c.sha(p) for p in (c.REG,c.COV,c.LEARN)}))
    hs=c.read(c.PARENT)['online_external_sha256'];result={}
    for name,check in (('b1_open_chart_and_op_stability',lambda:first_bites(g,hs,result)),
                       ('per_hold_passive_after_active',lambda:hold(g,hs,result)),
                       ('terminal_stroke_and_single_shot_cert',lambda:terminal(g,hs,result)),
                       ('alignment_prior_and_cold_wake',lambda:anchors(g,result) and cold(g,result))):
        try:gates[name]=bool(check())
        except Exception as exc:
            result['error']=dict(gate=name,error=str(exc),traceback=traceback.format_exc());gates[name]=False
        if not gates[name]:break
    c.put(c.READY,result)
    c.put(c.PRE,dict(passed=all(x is True for x in gates.values()),gates=gates,started_sha256=c.sha(c.START),native=c.native(),
        evidence={c.key(p):c.sha(p) for p in (c.READY,c.SMOKE)},directed=result))
    print(gates,result.get('error',''),flush=True)


if __name__=='__main__':run()
