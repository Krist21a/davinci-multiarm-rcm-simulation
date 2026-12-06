"""Two disjoint full calibration passes. No reference solver or truth on the timed optical channel."""
from collections import Counter
from contextlib import contextmanager
import os
import shutil
import subprocess
import sys
from threading import Thread

import numpy as np

import s2c_preflight_v2 as base
import s2c_protocol_v3 as c
from s2b_score import profile
from s2u3a_sensors_v1 import read_stream


class Channel(base.Optical):
    def launch(self,mode):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_preflight_worker_v3.py'),
            self.mem.name,mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def reader():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=reader,daemon=True).start()
        ack=self.receive(180)
        assert {k:v for k,v in ack.items() if k!='hit_pixel_audit'}==dict(ready=True,mode=mode,pid=self.proc.pid,
            legacy_comparator=mode=='pair',synthetic_warmups=5)
        assert bool(ack['hit_pixel_audit'])==(mode=='pair')
        self.serial=0;return ack


@contextmanager
def channel(mode):
    p=Channel(0)
    try:yield p,p.launch(mode)
    finally:
        p.close()
        if p.proc and p.proc.poll()!=0:raise RuntimeError(f'{mode} process exit: {p.proc.poll()}')


def frame_pairs(g,mode):
    sealed=c.read(c.v2.RECORDS)['episodes'];assert len(sealed)==80
    for m,h in c.data.episodes(g,'D2_cal'):
        e=m['episode'];old=sealed[e['index']]
        assert old['manifest']==h and e['seed']==old['seed']
        batch=[];prior=None;prior_cut=None
        for f,prev in zip(m['frames'],old['frames'],strict=True):
            assert (prev['sha256'],prev['frame'],prev['role'],prev['seed'])==(f['sha256'],f['name'],f['role'],f['rgbd_seed'])
            hint=prev['prior_mm']
            assert hint is None or (type(hint) is float and f['role']=='work_open' and not f['closed'])
            expected=prior if f['role']=='work_open' and prior_cut==f['closures'] else None
            assert hint==expected,'unbound optical prior'
            review=prev['review']
            if review:
                prior=(0. if review['action']=='UNCUT' else review['s_hat_mm']) if (
                    not review['conflict'] and review['action'] in ('UNCUT','BELOW_CERT')) else None
                prior_cut=f['closures']
            with c.data.packet(g,m,f) as a:
                pkt=read_stream(a,'hd','stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                R,t=a['hd_cam_R'],a['hd_cam_t']
                truth=(a['label_tcp_M'][:3,3]-t)@R if mode=='pair' else None
            batch.append((f,pkt,R,t,hint,truth))
        yield m,batch


def timing(g):
    rig=next(x for x in c.read(c.ROOT/'config/endoscope/rcm_config.json') if x['arm']=='ecm')
    records=[]
    with channel('timing') as (p,ack):
        for m,batch in frame_pairs(g,'timing'):
            replies=[]
            for f,pkt,R,t,hint,_ in batch:
                fam='review' if f['role'].startswith('review_closed') else 'work'
                replies.append(p.image_decision(pkt,R,t,'WORK',fam,f['role'] in ('loaded_ref','review_closed_ref'),hint))
            anchor=offset=None;items=[]
            for (f,pkt,R,t,hint,_),ans in zip(batch,replies,strict=True):
                role=f['role'];obs=ans.get('view')
                if role=='loaded_ref' and obs and obs.get('tool_uv') is not None:anchor=np.asarray(obs['center'])
                screen,updated=base.optical_step(f,ans,offset,anchor,R,t,pkt[2],rig)
                if not role.startswith('review_closed'):offset=updated
                truth=base.challenge_match(m,f,screen,R,t,pkt[2]) if role=='occlusion_closed' else None
                # Timed response is already fixed. Labels/fixture metadata cannot be seen by the worker.
                items.append(dict(frame=f['name'],sha256=f['sha256'],role=role,closed=f['closed'],at_entrance=f['at_entrance'],
                    no_obstacle=f['obstacle_step'] is None,prior_mm=hint,challenge=truth,view=screen,wall_ms=ans['wall_ms'],
                    worker_ms=ans['worker_ms'],cuda_ms=ans.get('cuda_ms'),cuda_detail_ms=ans.get('cuda_detail_ms'),
                    kernel_ms=ans.get('kernel_ms'),action=ans['action'],raw_action=ans['raw_action'],reason=ans.get('reason'),
                    chart=ans.get('chart') is not None,tool=ans.get('tool') is not None,pose_reason=ans.get('pose_reason'),
                    tcp=ans.get('pose_tcp_m'),fallback=ans.get('roi_fallback')))
            records.append(dict(index=m['episode']['index'],frames=items))
            if len(records)%10==0:print('timing',len(records),'/80',flush=True)
    c.put(c.TIME,dict(mode=ack,started_sha256=c.sha(c.START),episodes=records))


def paired(g):
    episodes=[]
    with channel('pair') as (p,ack):
        for m,batch in frame_pairs(g,'pair'):
            items=[]
            for f,(rgb,z,K),R,t,_,truth in batch:
                p.serial+=1;p.image[:]=rgb;p.depth[:]=z
                msg=dict(tick=p.serial,epoch=p.serial,K=np.asarray(K,float).tolist(),R=R.tolist(),t=t.tolist(),state='WORK',reference=False)
                r=p.ask(dict(observation=msg,family='work'))
                assert (r['state'],r['tick'],r['epoch'])==('WORK',p.serial,p.serial)
                r.update(frame=f['name'],sha256=f['sha256'],truth_camera_m=truth.tolist());items.append(r)
            episodes.append(dict(index=m['episode']['index'],frames=items))
            if len(episodes)%10==0:print('paired',len(episodes),'/80',flush=True)
    c.put(c.PAIR,dict(mode=ack,started_sha256=c.sha(c.START),episodes=episodes))


def quant(rows):
    vs=list(rows);assert np.isfinite(vs).all()
    return dict(profile(vs),over_200ms=sum(x>200 for x in vs))


def metrics(time,pair):
    fs=[f for e in time['episodes'] for f in e['frames']]
    rs=[f for e in pair['episodes'] for f in e['frames']]
    assert len(fs)==len(rs)==1405 and len({f['sha256'] for f in fs})==1405 and [f['sha256'] for f in fs]==[f['sha256'] for f in rs]
    complete=[f for f in fs if f['raw_action']=='work' and f['cuda_detail_ms'] is not None and f['cuda_ms'] is not None]
    q={k:quant(f[k] for f in fs) for k in ('wall_ms','worker_ms')}
    q['cuda_ms']=quant(f['cuda_ms'] for f in complete)
    for k in ('detector','slit'):q[k+'_ms']=quant(f['cuda_detail_ms'][k] for f in complete)
    q['cpu_ms']=quant(f['worker_ms']-f['cuda_ms'] for f in complete)
    assert all(abs(f['cuda_detail_ms']['detector']+f['cuda_detail_ms']['slit']-f['cuda_ms'])<1e-4 for f in complete)
    ks=[f['kernel_ms'] for f in complete if f['kernel_ms'] is not None]
    local={}
    for name,target in (('hits',4),('refine',6)):
        full=[s for s in ks if s[name+'_calls']==target]
        local[name]=dict(call_count_histogram=dict(Counter(s[name+'_calls'] for s in ks)),calls_per_full_frame=target,
            dll_ms=profile([s[name+'_ms'] for s in full]),whole_callback_ms=profile([s[name+'_total_ms'] for s in full]),
            full_frames_whole_callbacks_under_1ms=sum(s[name+'_total_ms']<1 for s in full))
    joint=[r for r in rs if r['old']['accepted'] and r['new']['accepted']]
    delta=profile([float(1000*np.linalg.norm(np.subtract(r['new']['tcp'],r['old']['tcp']))) for r in joint])
    def errors(side):
        d=np.array([np.subtract(r[side]['tcp'],r['truth_camera_m'])*1000 for r in joint])
        if not len(d):return dict(n=0,p50=None,p95=None,signed_z=None,outlier_frames=[])
        n=np.linalg.norm(d,axis=1)
        return dict(n=len(d),p50=float(np.median(n)),p95=float(np.percentile(n,95)),signed_z=float(np.median(d[:,2])),
                    outlier_frames=[r['sha256'] for r,dist in zip(joint,n) if dist>2.])
    old,new=map(errors,('old','new'))
    differences={k:abs(old[k]-new[k]) if joint else None for k in ('p50','p95','signed_z')}
    inconsistent=[f['sha256'] for f,r in zip(fs,rs) if f['pose_reason']!=r['new']['reason'] or f['tool']!=r['new']['accepted'] or
                  f['fallback']!=r['new']['fallback'] or
                  (f['tool'] and not np.allclose(f['tcp'],r['new']['tcp'],rtol=0,atol=1e-12))]
    eq=dict(n=len(rs),common_accepted=len(joint),accepted_old=sum(r['old']['accepted'] for r in rs),accepted_new=sum(r['new']['accepted'] for r in rs),
        accepted_disagreements=sum(r['old']['accepted']!=r['new']['accepted'] for r in rs),reason_disagreements=sum(r['old']['reason']!=r['new']['reason'] for r in rs),
        reasons=dict(Counter(f"{r['old']['reason']} -> {r['new']['reason']}" for r in rs if r['old']['reason']!=r['new']['reason'])),
        old_fallback=sum(r['old']['fallback'] for r in rs),new_fallback=sum(r['new']['fallback'] for r in rs),tcp_delta_mm=delta,
        old_error_mm=old,new_error_mm=new,error_diff_mm=differences,outliers_identical=old['outlier_frames']==new['outlier_frames'],
        timed_vs_paired_differences=len(inconsistent))
    clean=[f for f in fs if f['closed'] and f['at_entrance'] and f['no_obstacle']]
    occ=[f for f in fs if f['role']=='occlusion_closed']
    fg=dict(clean_frames=len(clean),clean_observed=sum(f['view']['objects'] is not None for f in clean),
        false_objects=sum(bool(f['view']['objects']) for f in clean),false_parallax=sum(f['view']['mode']=='parallax' for f in clean),
        occluded_frames=len(occ),matched_objects=sum(bool(f['challenge']['matched']) for f in occ),
        clearance_px=profile([f['view']['clearance_px'] for f in occ if f['view']['clearance_px'] is not None]),
        legal_steps_deg=profile([float(np.linalg.norm(f['view']['delta_deg'])) for f in occ if f['view']['legal'] and f['view']['delta_deg'] is not None]))
    gates=dict(timing=len(complete)==1405 and q['wall_ms']['p95']<=150,
        accept_and_reason=not inconsistent and not eq['accepted_disagreements'] and not eq['reason_disagreements'],tcp_delta=bool(joint) and
        delta['p50']<=1e-4 and delta['p95']<=1e-3 and delta['max']<=.02,
        tcp_accuracy=bool(joint) and eq['outliers_identical'] and max(differences.values())<=1e-4,roi_fallback=eq['new_fallback']==0,
        foreground=fg['clean_frames']==fg['clean_observed']==844 and fg['false_objects']==fg['false_parallax']==0 and
        fg['occluded_frames']==fg['matched_objects']==32)
    return gates,dict(complete=len(complete),profiles=q,local_kernels=local),eq,fg


def green(p):
    if not p.is_file():return False
    a=c.read(p)
    return a['success'] is True and a['tests_run']>0 and not any(a[k] for k in ('errors','failures','skipped'))


def run():
    g=c.start('offline');assert c.PLAN.is_file() and not any(p.exists() for p in (c.START,c.PRE,c.PROTO,c.STORE))
    assert c.historical()==c.read(c.PLAN)['history']
    bind=c.native();cc=shutil.which('g++')
    candidate=c.DLL.with_name('s2c_pose_kernels_v3_candidate_corrected.dll')
    c.put(c.NATIVE,dict(binding=bind,command=[cc,'-O3','-std=c++17','-shared','-static-libstdc++','-static-libgcc',str(c.CPP),'-o',str(candidate)],
        publication='Development-only first build superseded before pre-registration of source/DLL and before calibration access. Corrected candidate bytes published to final path. No v1/v2 binaries replaced.',
        compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0]))
    rg={k:green(p) for k,p in (('main_regression',c.REG),('learning_regression',c.LEARN))}
    names=[t for t in c.read(c.LEARN)['tests'] if t.startswith('test_stage2_s2c_v3.')]
    suite={'test_hits_real_synthetic_cad_matches_reference_and_uses_both_jaws','test_native_tie_keeps_smallest_face_then_first_jaw',
        'test_refine_matches_scipy_seed_with_rotation_noise_and_outlier','test_refine_inactive_active_bounds_and_fail_closed_refusals',
        'test_install_boundary_allows_pinned_dll_and_denies_writes_and_holdouts','test_actual_frozen_jacobian_clearance_and_legal_parallax',
        'test_reader_final_gates_worker_joint_stream_and_response_kernel_metrics','test_read_source_remains_fp32_and_work_has_single_synchronize'}
    exercised=suite.issubset({s.rsplit('.',1)[-1] for s in names}) and rg['learning_regression']
    assert all(rg.values()) and exercised,'failed prerequisites'
    c.put(c.START,dict(plan=c.sha(c.PLAN),sources={c.key(p):c.sha(p) for p in c.SOURCES},native_binding=c.sha(c.NATIVE),
        regressions={c.key(p):c.sha(p) for p in (c.REG,c.LEARN,c.COV)},learning_v3_tests=names,
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}))
    # Use the exact v2 ready reconstruction/scoring separation, with fresh predictions.
    from types import SimpleNamespace
    ready_io=SimpleNamespace(**(vars(c)|{'PARENT':c.v2.PARENT}))
    with channel('ready') as (p,_):c.bind(base.ready_predictions,c=ready_io)(g,p)
    timing(g);paired(g)
    ready=c.bind(base.ready_score,c=ready_io)(g)
    a,b=c.read(c.TIME),c.read(c.PAIR);gates,tm,eq,fg=metrics(a,b)
    audit=b['mode']['hit_pixel_audit']
    hits_ok=len(audit)==3 and all(z['visible_pixels']>=10 and not z['disagreements'] and z['refused_batches']<z['calls'] and max(z[k] for k in
        ('local_max_abs_m','side_max_abs','depth_max_abs_m'))<=1e-12 for z in audit)
    gates.update(ready_staging=ready['passed'],synthetic_numerics_and_parallax=exercised and hits_ok,**rg)
    assert set(gates)==set(c.GATES)
    c.put(c.PRE,dict(passed=all(gates.values()),gates=gates,timing=tm,equivalence=eq,foreground=fg,ready=ready,
        numerical_tests=names,processes=[a['mode'],b['mode']],precision=c.read(c.PLAN)['precision'],started_sha256=c.sha(c.START),
        evidence={c.key(p):c.sha(p) for p in (c.TIME,c.PAIR,c.READY)},native=bind,live_attempts=0))
    print('preflight',gates,flush=True)


if __name__=='__main__':run()
