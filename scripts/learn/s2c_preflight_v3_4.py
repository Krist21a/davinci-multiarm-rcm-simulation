"""Directed single-pass v3.3 exposure replay; no study labels on the optical pipe."""
from contextlib import contextmanager
import subprocess
from threading import Thread
import time
import traceback

import numpy as np

import s2c_preflight_v3 as old
import s2c_protocol_v3_4 as c
import run_stage2_s2c_closed_loop_v3_4 as runner
from render_twin_unprinted import make_stream_rgbd
from m5_v3_rigid_fk_v2 import CutterFK


class Channel(old.Channel):
    def launch(self,mode):
        assert mode in ('ready','timing','pair')
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_preflight_worker_v3_4.py'),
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


def exposure(p,f,rgb,z,K,*,prior=None,commit=None,offset=0):
    o=dict(R=f['R'],t=f['t'],K=K.tolist(),tick=f['tick']+offset,epoch=f['epoch'],state=f['state'],reference=f['reference'])
    if f['state']=='WORK':o['prior_mm']=prior
    start=time.perf_counter_ns();p.image[:]=rgb;p.depth[:]=z;r=p.request(o)
    wall=(time.perf_counter_ns()-start)*1e-6
    assert (r['state'],r['epoch'],r['tick'])==(o['state'],o['epoch'],o['tick'])
    r=dict(r,observer_wall_ms=r['wall_ms'],wall_ms=wall,action='timeout' if wall>200 else r['action'])
    if o['reference']:
        ok=bool(commit and commit(r))
        assert p.request(dict(commit=ok,tick=o['tick'],state=o['state']))==dict(committed=ok)
        r['reference_committed']=ok
    return r


def calibration():
    model=CutterFK(**{k:np.array(v) if type(v) is list else v for k,v in c.read(c.ROOT/'validation/task/m5_v3_rigid_fk_v2.json')['calibration'].items()})
    assert not (c.ROOT/'config/scenes/davinci_si_articulated_verified/rcm_config.json').is_file()
    assert c.read(c.META[2])['arms']['psm2']['instrument']=='420179'
    shaft=next(a['limits'] for a in c.read(c.META[0]) if a['arm']=='psm2')
    wrist=c.read(c.META[1])['kinematics']
    limits=np.array([[-shaft['yaw_deg'],shaft['yaw_deg']],[-shaft['pitch_deg'],shaft['pitch_deg']],[shaft['insertion_min'],shaft['insertion_max']],
        wrist['roll_limits_rad'],wrist['wrist_pitch_limits_rad'],wrist['wrist_yaw_limits_rad']]).T
    return model,limits


def ik(model,limits,q,point,d,op,staging=False):
    try:
        a=runner.solve_inplane(model.pose,np.array(q,float),limits,np.array(point,float),np.array(d,float),np.array(op,float),staging=staging)
    except runner.Stop as exc:return dict(converged=False,reason=str(exc),reserve_deg=None,elevation_deg=None,q=None)
    return dict(converged=True,q=list(map(float,a['q'])),reserve_deg=float(a['reserve_deg']),elevation_deg=float(a['elevation_deg']))


def optics(g,hs,episodes,model,limits):
    ready=[];charts=[];reads=[]
    with channel('ready') as (p,_):
        for i,e in enumerate(episodes):
            f=e['frames'][0];assert f['tag']=='loaded_ready' and f['state']=='HOLD' and f['reference'] and f['closed']
            with packet(g,hs,i,f) as a:r=p.image_decision((a['rgb'],a['depth'],a['K']),f['R'],f['t'],'HOLD','ready',True)
            s=r.get('staging');sol=None
            if r['action']=='in_band' and s and abs(r['e_out_mm'])<=.12 and 0<=r['MAD_out_mm']<=.15:
                sol=ik(model,limits,e['ready_q'],s['row0'],s['direction'],s['opening'],True)
                if sol['converged'] and np.allclose(sol['q'],e['ready_q'],atol=1e-6,rtol=0):sol['converged']=False
            ready.append(dict(episode=i,sensor=f['sensor_sha256'],decision=r,ik=sol))
    for i in (0,1,3,4,2):
        e=episodes[i];f,w=e['frames'][2:4]
        assert (f['state'],f['tag'],w['state'],w['tag'])==('WORK','entrance_work_ref','READ','review_ref') and f['reference'] and w['reference'] and f['closed'] and w['closed']
        with pipe() as p:
            with packet(g,hs,i,f) as a:ref=exposure(p,f,a['rgb'],a['depth'],a['K'],commit=lambda r:r['action']=='work' and all(r.get(k) is not None for k in ('chart','tool','view')))
            secondary=0. if ref.get('uncut') else ref.get('mm')
            def conflict(r):
                primary=0. if r['action']=='UNCUT' else r.get('s_hat_mm')
                return primary is not None and secondary is not None and abs(primary-secondary)>.80
            with packet(g,hs,i,w) as a:
                rgb,z,K=a['rgb'],a['depth'],a['K']
                commit=lambda r:r['action']=='UNCUT' and ref['reference_committed'] and not conflict(r)
                read=exposure(p,w,rgb,z,K,commit=commit);read['conflict']=conflict(read)
                if i==2:
                    seed=w['rgbd_seed'];native=a['native_depth']
                    rgb0,z0,_=make_stream_rgbd(rgb,native,K,e['job']['sigma_m'],seed)
                    assert np.array_equal(rgb0,rgb) and np.array_equal(z0,z),'cannot reproduce original noise model'
                    for offset in range(3):
                        if offset:
                            _,z1,_=make_stream_rgbd(rgb,native,K,e['job']['sigma_m'],seed+offset)
                            read=exposure(p,w,rgb,z1,K,offset=offset,commit=commit);read['conflict']=conflict(read)
                        reads.append(dict(seed=seed+offset,at_pause=offset+1,decision=read,reference_ok=ref['reference_committed'],sensor=w['sensor_sha256']))
                        if not ref['reference_committed'] or read['action']!='UNKNOWN' or read['conflict']:break
                    continue
            f5=e['frames'][5];assert f5['tag']=='closed_alignment' and f5['closed'] and not f5['reference']
            assert all(f['closed'] for f in e['frames'][2:6]) and not any(x['kind']=='grip' and w['tick']<=x['world_tick']<=f5['tick'] for x in e['events'])
            obs=None
            if ref['reference_committed'] and read['reference_committed']:
                with packet(g,hs,i,f5) as a:obs=exposure(p,f5,a['rgb'],a['depth'],a['K'],prior=0.)
            charts.append(dict(episode=i,work_ref=ref,read_ref=read,prior_mm=0. if obs else None,decision=obs,sensor=f5['sensor_sha256']))
    c.put(c.READY,dict(ready=ready,alignment=charts,read_pause=reads,started_sha256=c.sha(c.START)))


def unit(v):
    n=np.linalg.norm(v);assert np.isfinite(n) and n>1e-9
    return v/n


def audit(g,hs,episodes,model,limits):
    a=c.read(c.READY);rows=[];paths=[]
    for x in a['ready']:
        i=x['episode'];n=f'ep{i}/scoring_000.npz';p=c.prior.STORE/n;g.allowed.add(p)
        assert episodes[i]['frames'][0]['scoring_sha256']==hs[n]
        with np.load(c.checked(p,hs[n]),allow_pickle=False) as lab:nodes=lab['nodes']
        assert nodes.shape==(14,24,3) and np.isfinite(nodes).all()
        centres=nodes[:,11:13].mean(1)
        s=x['decision'].get('staging');sol=x['ik'];err=float(1000*np.linalg.norm(centres[0]-s['row0'])) if s else None
        rows.append(dict(episode=i,scoring_sha256=hs[n],row0_error_mm=err,ik=sol,passed=bool(sol and sol['converged'] and sol['reserve_deg']>=1.8 and err<=1.5)))
        if i not in (0,5,6,7):continue
        samples=[];q=episodes[i]['ready_q']
        for quarter in range(37):
            along=quarter/4;j=int(along);u=along-j
            tangents=[centres[min(k+1,13)]-centres[max(0,k-1)] for k in (j,j+1)]
            chord=(1-u)*(nodes[j,22]-nodes[j,1])+u*(nodes[j+1,22]-nodes[j+1,1]);op=unit(chord)
            direction=(1-u)*unit(tangents[0])+u*unit(tangents[1]);d=unit(direction-op*(direction@op))
            z=ik(model,limits,q,(1-u)*centres[j]+u*centres[j+1],d,op)
            samples.append(dict(material_row=along,**z))
            if z['converged']:q=z['q']
        paths.append(dict(episode=i,guide_band_m=episodes[i]['job']['guide_band_m'],samples=samples,
            passed=all(z['converged'] and z['reserve_deg']>=1.8 for z in samples)))
    charts=a['alignment'];reads=a['read_pause']
    okcharts=[bool(x['decision'] and x['decision']['action']=='work' and x['decision']['chart'] is not None and x['decision']['tool'] is not None) for x in charts]
    false=sum(x['decision']['action']=='TARGET_CERT' for x in reads)
    read_ok=2<=len(reads)<=3 and reads[0]['decision']['action']=='UNKNOWN' and all(not x['decision']['conflict'] and x['reference_ok'] for x in reads) and reads[-1]['decision']['action']=='UNCUT' and reads[-1]['decision']['reference_committed'] and not false
    gates=dict(ready_inplane=len(rows)==10 and all(r['passed'] for r in rows),alignment_prior=len(charts)==4 and all(okcharts),
        guide_path=len(paths)==4 and all(r['passed'] for r in paths),read_unknown=bool(read_ok))
    return gates,dict(ready=rows,guides=paths,alignment=charts,read_pause=reads,negative_read_draws=len(reads),false_targets=false)


def run():
    g=c.start('offline');c.require_smoke();plan=c.read(c.PLAN)
    assert c.historical()==plan['history'] and not any(p.exists() for p in (c.START,c.READY,c.PRE,c.PROTO,c.STORE))
    for n,h in plan['inputs'].items():c.checked(c.ROOT/n,h)
    gates=dict.fromkeys(c.GATES);gates.update(frozen_v3_3=True,smoke=True,main_regression=old.green(c.REG),learning_regression=old.green(c.LEARN))
    assert gates['main_regression'] and gates['learning_regression']
    c.put(c.START,dict(plan=c.sha(c.PLAN),sources={c.key(p):c.sha(p) for p in c.SOURCES},native_binding=c.sha(c.NATIVE),
        regressions={c.key(p):c.sha(p) for p in (c.REG,c.COV,c.LEARN)}))
    hs=c.read(c.PARENT)['online_external_sha256'];es=[];result={}
    try:
        for i,j in enumerate(c.prior.matrix()):
            n=f'ep{i}/episode.json';p=c.prior.STORE/n;g.allowed.add(p);e=c.read(c.checked(p,hs[n]))
            assert e['attempt']==1 and e['job']==j;es.append(e)
        model,limits=calibration();optics(g,hs,es,model,limits)
        evaluated,result=audit(g,hs,es,model,limits);gates.update(evaluated)
    except Exception as exc:result=dict(error=str(exc),traceback=traceback.format_exc())
    c.put(c.PRE,dict(passed=all(x is True for x in gates.values()),gates=gates,directed=result,
        inherited_preflight=plan['history']['v3_3_preflight'],native=c.native(),started_sha256=c.sha(c.START),evidence={c.key(p):c.sha(p) for p in (c.SMOKE,c.READY) if p.exists()}))
    print(gates,result.get('error',''),flush=True)


if __name__=='__main__':run()
