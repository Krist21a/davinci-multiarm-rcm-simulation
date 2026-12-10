"""One paired pass; sensor-only subprocess times the actual new WORK path before the old solve."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time

import numpy as np

import s2c_protocol_v2 as c
from s2b_score import profile
from run_stage2_s2b_m6a_v2 import Bridge
from s2u3a_sensors_v1 import read_stream


class Optical(Bridge):
    def start(self):
        path=c.HERE/'s2c_preflight_worker_v2.py'
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(path),self.mem.name],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def receive():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=receive,daemon=True).start();assert self.receive(150)==dict(ready=True,synthetic_warmups=5)
        self.serial=0
    def ask(self,msg):
        self.proc.stdin.write(json.dumps(msg,allow_nan=False)+'\n');self.proc.stdin.flush()
        return self.receive(60)
    def image_decision(self,pkt,R,t,state,family,reference,prior=None):
        rgb,z,K=pkt;self.serial+=1
        msg=dict(tick=self.serial,epoch=self.serial,K=np.asarray(K,float).tolist(),R=np.asarray(R).tolist(),t=np.asarray(t).tolist(),state=state,reference=reference)
        if prior is not None:msg['prior_mm']=prior
        start=time.perf_counter_ns()
        self.image[:]=rgb;self.depth[:]=z
        ans=self.ask(dict(observation=msg,family=family))
        wall=(time.perf_counter_ns()-start)*1e-6
        assert (ans['state'],ans['epoch'],ans['tick'])==(state,self.serial,self.serial)
        raw=ans['action'];ans.update(action='timeout' if wall>200 else raw,worker_ms=ans['wall_ms'],wall_ms=wall)
        return ans


def ready_predictions(g,pipe):
    runs=c.read(c.v1.OUT/'s2c_summary.json')['trajectories'];hs=c.read(c.PARENT)['external_sha256'];out=[]
    for i,r in enumerate(runs):
        f=r['decisions'][0];assert f['serial']==0 and f['tag']=='loaded_ready' and f['state']=='HOLD' and f['reference'] and f['closed']
        n=f'ep{i}/sensor_000.npz';p=c.v1.STORE/n;g.allowed.add(p);c.checked(p,hs[n]);assert hs[n]==f['sensor_sha256']
        with np.load(p,allow_pickle=False) as a:
            ans=pipe.image_decision((a['rgb'],a['depth'],a['K']),f['R'],f['t'],'HOLD','ready',True)
        out.append(dict(index=i,seed=r['job']['seed'],sensor=hs[n],decision=ans))
    assert len(out)==10
    c.put(c.READY,dict(source=c.sha(c.PARENT),predictions=out))


def unit(v):
    a=np.asarray(v,float);n=np.linalg.norm(a);assert a.shape==(3,) and np.isfinite(n) and n>1e-8
    return a/n


def ready_score(g):
    fixture=c.read(c.ROOT/'config/learn/markerless_stage2_d2_v3_registered.json')['fixture']
    out=[];hs=c.read(c.PARENT)['external_sha256']
    for x in c.read(c.READY)['predictions']:
        n=f"ep{x['index']}/scoring_000.npz";p=c.v1.STORE/n;g.allowed.add(p)
        with np.load(c.checked(p,hs[n]),allow_pickle=False) as a:
            nodes=a['nodes'];assert nodes.shape==(14,24,3)
        centre=nodes[:,11:13].mean(1);d=unit(centre[10]-centre[0]);op=nodes[0,14]-nodes[0,9];op=unit(op-d*(op@d))
        ent=centre[0]-.005*d;z=x['decision'];s=z.get('staging');record=dict(**x,scoring=hs[n],truth_entrance=ent.tolist(),truth_d=d.tolist(),truth_op=op.tolist(),error=None)
        if z['action']=='in_band' and s is not None and z['wall_ms']<=200:
            arc=lambda a,b:float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1.,1.))))
            record['error']=dict(entrance_mm=float(1000*np.linalg.norm(np.asarray(s['entrance'])-ent)),
                direction_deg=arc(s['direction'],d),opening_deg=arc(s['opening'],op),
                fixture_entrance_mm=float(1000*np.linalg.norm(s['entrance']-(centre[0]-.005*np.asarray(fixture['v'])))))
        out.append(record)
    es=[v['error'] for v in out if v['error'] is not None]
    stats={k:profile([e[k] for e in es]) for k in ('entrance_mm','direction_deg','opening_deg','fixture_entrance_mm')}
    passed=len(es)==10 and all(stats[k]['max']<=v for k,v in (('entrance_mm',2.5),('direction_deg',6),('opening_deg',6)))
    return dict(n=len(out),valid=len(es),stats=stats,passed=passed,rows=out)


def optical_step(f,ans,offset,anchor,R,t,K,rig):
    import s2c_markerless_view_v2 as view
    obs=ans.get('view');out=dict(objects=None,clearance_px=None,mode=None,delta_deg=None,legal=False,refusal=None,measured_current_tool=False)
    if obs is None:return dict(out,refusal=ans.get('view_reason') or ans.get('reason') or 'no bilateral view'),offset
    out['objects']=obs['objects'];out['measured_current_tool']=obs.get('tool_uv') is not None
    if anchor is None:return dict(out,refusal='missing loaded optical reference'),offset
    q=np.asarray(f['ecm_q'])
    try:
        out['clearance_px']=view.clearance(obs,offset)
        st,updated=view.steer(obs,offset,anchor,q,R,t,K[2],rig)
        inside=lambda x:-2-1e-8<=x[0]<=4.5+1e-8 and -1.5-1e-8<=x[1]<=4.5+1e-8
        if st:
            delta=np.asarray(st['delta_deg']);out.update(mode=st['mode'],delta_deg=delta.tolist(),
                legal=bool(inside(q) and inside(q[:2]+delta) and np.linalg.norm(delta)<=1.25+1e-8))
        elif out['measured_current_tool']:out.update(mode='stay',legal=bool(inside(q)))
        else:out['refusal']='current tool unavailable'
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
        out['refusal']=str(e);updated=offset
    return out,updated if out['measured_current_tool'] else None


def challenge_match(m,f,screen,R,t,K):
    idx=f['obstacle_step']
    if idx is None:return None
    centre=(np.asarray(m['obstacle_positions'][idx]['position'])-t)@R;assert centre[2]>0
    uv=np.array([639.5,479.5])-K[2]*centre[:2]/centre[2]
    return dict(projected_uv=uv.tolist(),axial_m=float(centre[2]),matched=any(
        np.all(uv>=np.asarray(lo)-.5) and np.all(uv<=np.asarray(hi)+.5) and abs(zz-centre[2])<=.004
        for lo,hi,zz in (screen['objects'] or [])))


def collect(g,pipe):
    rig=next(x for x in c.read(c.ROOT/'config/endoscope/rcm_config.json') if x['arm']=='ecm')
    records=[]
    for m,mhash in c.data.episodes(g,'D2_cal'):
        e=m['episode'];anchor=offset=prior=prior_cut=secondary=None;items=[]
        for f in m['frames']:
            role=f['role'];review=role.startswith('review_closed');isref=role in ('loaded_ref','review_closed_ref')
            if f['closures']!=prior_cut:prior=None
            hint=prior if role=='work_open' and not f['closed'] else None
            with c.data.packet(g,m,f) as a:
                pkt=read_stream(a,'hd','stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                R,t=a['hd_cam_R'],a['hd_cam_t'];K=pkt[2]
            ans=pipe.image_decision(pkt,R,t,'WORK','review' if review else 'work',isref,hint)
            compare=pipe.ask({'compare':True})
            obs=ans.get('view')
            if role=='loaded_ref' and obs and obs.get('tool_uv') is not None:anchor=np.asarray(obs['center'])
            screen,upd=optical_step(f,ans,offset,anchor,R,t,K,rig)
            if not review:offset=upd
            truth=challenge_match(m,f,screen,R,t,K) if role=='occlusion_closed' else None
            extra=None
            if not review and f['closed']:
                secondary=(f['closures'],0. if ans.get('uncut') else ans.get('mm')) if ans['action']=='work' else None
            if review:
                extra=pipe.image_decision(pkt,R,t,'READ','primary',isref)
                a=0. if extra['action']=='UNCUT' else extra.get('s_hat_mm')
                b=secondary[1] if secondary and secondary[0]==f['closures'] else None
                conflict=a is not None and b is not None and abs(a-b)>.80
                prior=float(a) if a is not None and not conflict and extra['action'] in ('UNCUT','BELOW_CERT') else None
                prior_cut=f['closures'];extra=dict(action=extra['action'],s_hat_mm=extra.get('s_hat_mm'),conflict=conflict)
            items.append(dict(frame=f['name'],sha256=f['sha256'],role=role,closed=f['closed'],at_entrance=f['at_entrance'],
                no_obstacle=f['obstacle_step'] is None,seed=f['rgbd_seed'],prior_mm=hint,comparison=compare,view=screen,challenge=truth,
                wall_ms=ans['wall_ms'],worker_ms=ans['worker_ms'],cuda_ms=ans['cuda_ms'],action=ans['action'],raw_action=ans.get('raw_action'),
                numeric_work_mm=ans.get('mm'),tool=ans.get('tool') is not None,chart=ans.get('chart') is not None,review=extra))
        result=dict(index=e['index'],seed=e['seed'],manifest=mhash,frames=items)
        c.put(c.OUT/f"cal_{e['index']:02d}_v2.json",result);records.append(result)
        if (e['index']+1)%10==0:print('D2_cal completed',e['index']+1,'/80',flush=True)
    return records


def aggregate(records):
    fs=[x for r in records for x in r['frames']];cs=[x['comparison'] for x in fs]
    assert len(records)==80 and len(fs)==1405 and len({f['sha256'] for f in fs})==1405
    delta=[v['tcp_delta_mm'] for v in cs if v['tcp_delta_mm'] is not None]
    a=dict(n=len(fs),accepted_new=sum(v['new_accepted'] for v in cs),accepted_old=sum(v['old_accepted'] for v in cs),
        accepted_disagreements=sum(v['old_accepted']!=v['new_accepted'] for v in cs),reason_disagreements=sum(v['old_reason']!=v['new_reason'] for v in cs),
        tcp_delta_mm=profile(delta),old_full_field_fallback=sum(v['old_fallback'] for v in cs),full_field_fallback=sum(v['new_fallback'] for v in cs),
        wall_ms=profile([x['wall_ms'] for x in fs]),cuda_ms=profile([x['cuda_ms'] for x in fs if x['cuda_ms'] is not None]),
        over_200ms=sum(x['wall_ms']>200 for x in fs),both_chart_and_tool=sum(x['tool'] and x['chart'] for x in fs))
    clean=[x for x in fs if x['closed'] and x['at_entrance'] and x['no_obstacle']];occ=[x for x in fs if x['role']=='occlusion_closed']
    assert len(occ)==32
    def group(xs):
        return dict(n=len(xs),view_available=sum(x['view']['objects'] is not None for x in xs),
            object_frames=sum(bool(x['view']['objects']) for x in xs),parallax=sum(x['view']['mode']=='parallax' for x in xs))
    wc=group([x for x in clean if x['role']=='work_closed_entrance']);assert wc['n']==275
    b=dict(clean_work_entrance=wc,all_clean_closed=group(clean),by_role={role:group([x for x in clean if x['role']==role]) for role in sorted({x['role'] for x in clean})},
        occluded=dict(**group(occ),true_object_frames=sum(x['challenge']['matched'] for x in occ),
            clearance_px=profile([x['view']['clearance_px'] for x in occ if x['view']['clearance_px'] is not None]),
            legal_steps_deg=profile([float(np.linalg.norm(x['view']['delta_deg'])) for x in occ if x['view']['legal'] and x['view']['delta_deg'] is not None]),
            refusals=dict(Counter(x['view']['refusal'] for x in occ if x['view']['refusal']))))
    a['complete_work_frames']=sum(x['raw_action']=='work' and x['cuda_ms'] is not None for x in fs)
    return a,b


def run():
    g=c.start('offline');assert c.PLAN.is_file() and not any(p.exists() for p in (c.PRE,c.START,c.PROTO,c.STORE))
    h=c.historical();reg={c.key(p):c.sha(p) for p in (c.REG,c.LEARN,c.COV)}
    def green(p):
        r=c.read(p);return r['success'] is True and r['tests_run']>0 and not any(r[k] for k in ('errors','skipped','failures'))
    regression={k:green(p) for k,p in (('main_regression',c.REG),('learning_regression',c.LEARN))}
    c.put(c.START,dict(plan=c.sha(c.PLAN),sources={c.key(p):c.sha(p) for p in c.SOURCES},history=h,regression_sha256=reg))
    pipe=Optical(0)
    try:
        pipe.start();ready_predictions(g,pipe);records=collect(g,pipe)
    finally:pipe.close()
    c.put(c.RECORDS,dict(episodes=records,started=c.sha(c.START)));a,b=aggregate(records)
    r=ready_score(g);w=b['clean_work_entrance'];all_clean=b['all_clean_closed'];o=b['occluded']
    gates=dict(equivalence=bool(a['tcp_delta_mm']['n'] and not a['accepted_disagreements'] and not a['reason_disagreements'] and a['tcp_delta_mm']['max']<=1e-6),
        fallback=a['full_field_fallback']<=14,work_p95=a['complete_work_frames']==1405 and a['wall_ms']['p95']<=150,clean_foreground=w['view_available']==w['n'] and
        all_clean['parallax']==all_clean['object_frames']==0,occluded_detection=o['true_object_frames']==o['n'],ready_staging=r['passed'],**regression)
    c.put(c.PRE,dict(passed=all(gates.values()),gates=gates,hd_work=a,foreground=b,ready=r,started_sha256=c.sha(c.START),
        ready_sha256=c.sha(c.READY),observations_sha256=c.sha(c.RECORDS),regression_sha256=reg,live_attempts=0))
    print('Offline gates',gates,flush=True)


if __name__=='__main__':run()
