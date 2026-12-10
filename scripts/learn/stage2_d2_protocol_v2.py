"""Signed development-only plan. Precompute every seed/trajectory before simulation."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import stage2_world_b_protocol_v1 as parent

ROOT=parent.ROOT
PROTO=ROOT/'config/learn/markerless_stage2_d2_v2_registered.json'
OUT=parent.OUT.parent/'d2_v2'
STORE=Path('F:/davinci_m5_learn/markerless_stage2_d2_v1')
PFSTORE=STORE.with_name('markerless_stage2_d2_preflight_v2')
DRAFT='846e5f21d94f3c008b1fcabd9b0e5a128e8886577556bc92d123d6afda47a419'
SIGNED='f03c8ad7a6d1861671c6fcbfa6e9efcaf1c89b4a242d236421fb8d37b58d5cfe'
PARENT=parent.OUT/'delivery_manifest.json'
SIZES={'D2_train':(160,210000),'D2_cal':(80,220000),'D2_val':(60,230000),'D2_preflight':(10,242000)}
CASES=('nominal','relax_large','view_bias','occlusion_fixed','occlusion_moving')
BANDS=(.0001,.0005,.0015,None)
CYCLE=(7,8,9,10,9,10,8,9,10,7)
LOW=np.array([-2.,-1.5,.078]);HIGH=np.array([5.5,4.5,.088]);WORK=[3.,0.,.08]
PORTS=(24910,24911,24912,24913)
FILES=('stage2_d2_protocol_v2.py','stage2_world_b_driver_v2.py','collect_markerless_stage2_d2_v2.py',
       'audit_markerless_stage2_d2_v2.py','stage2_d2_closeout_v2.py','test_stage2_d2_v2_learning.py')
sha,read,put=parent.sha,parent.read,parent.put


def split_ok(k):
    if not isinstance(k,str) or k not in SIZES:
        raise PermissionError('unauthorized split')
    return k


def envelope_goal(t):
    if type(t) is not int or t not in (7,8,9,10):
        raise ValueError('unauthorized terminal target')
    return 10 if t==10 else 9


def frame_seeds(seed,serial):
    if type(serial) is not int or not 0<=serial<128:
        raise ValueError('frame budget')
    return dict(rgbd_seed=512*seed+serial,fk_seed=512*seed+256+serial)


def lock():
    def audit(ev,args):
        if ev not in ('open','os.scandir','os.listdir','os.rename','os.mkdir','os.remove','os.rmdir','os.truncate','os.chdir'):
            return
        for obj in args[:2 if ev=='os.rename' else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):
                continue
            parts=Path(os.fsdecode(obj)).parts
            if any(s.casefold() in ('h2_confirm','h1_holdout','holdout_h1','d_train','d_cal','d_val') for s in parts):
                raise PermissionError('closed split')
            p=Path(os.path.abspath(os.fsdecode(obj)))
            if ev=='open' and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) or ev in ('os.scandir','os.listdir','os.chdir'):
                continue
            if p.is_relative_to(ROOT):
                testpaths={ROOT/'validation/safety'/n for n in ('regressions_markerless_stage2_u2.json','learning_tests_markerless_stage2_u2.json','fsm_unit_coverage_markerless_stage2_u2.json')}
                if p==PROTO and ev=='open' and args[2]&os.O_EXCL: continue
                if p in testpaths and ev=='open' and not p.exists(): continue
                if p==ROOT/'validation/safety' and ev=='os.mkdir': continue
                if p.is_relative_to(OUT) and ev in ('open','os.mkdir','os.rename'): continue
                raise PermissionError('historical write denied: '+str(p))
    sys.addaudithook(audit)


def verify_parents():
    assert sha(parent.PROTO)==DRAFT and sha(PARENT)==SIGNED
    p=read(PARENT);assert p['g0_passed'] and p['smoke_passed']
    for n,h in p['sha256'].items(): assert sha(ROOT/n)==h,n
    for n,h in read(parent.PROTO)['parent_sha256'].items(): assert sha(ROOT/n)==h,n
    return p


def targets(n,rng):
    # Integer allocations: exact total, rounded proportional marginals AND cells.
    shape=(4,5,4);idx=np.arange(80).reshape(shape);freq=np.array([.2,.2,.3,.3])
    A=[];lo=[];hi=[]
    def row(ids,low,high):
        x=np.zeros(80);x[ids.ravel()]=1;A.append(x);lo.append(low);hi.append(high)
    for b in range(4):
        for c in range(5): row(idx[b,c],n//20,n//20)
    for j,q in enumerate(freq):
        row(idx[:,:,j],round(n*q),round(n*q))
        for ids in [*idx[:,:,j],*idx[:,:,j].T]:
            count=n*len(ids)/20*q;row(ids,np.floor(count+1e-10),np.ceil(count-1e-10))
    a=np.broadcast_to(freq*n/20,shape).ravel()
    res=milp(rng.random(80),integrality=np.ones(80),bounds=Bounds(np.floor(a+1e-10),np.ceil(a-1e-10)),
             constraints=LinearConstraint(np.array(A),lo,hi))
    assert res.success
    counts=np.rint(res.x).astype(int).reshape(shape)
    cells={}
    for b in range(4):
        for c in range(5):
            available=counts[b,c].copy();seq=[];j=(b+3*c)%10
            while available.sum():
                t=CYCLE[j%10];j+=1
                if available[t-7]: seq.append(t);available[t-7]-=1
            cells[b,c]=seq
    return [cells[i%4,(i//4)%5][i//20] for i in range(n)]


def plan(k):
    split_ok(k);n,base=SIZES[k];rng=np.random.default_rng(base);pf=k=='D2_preflight'
    tt=list(CYCLE) if pf else targets(n,rng)
    classic=set(rng.permutation(n)[:n//4].tolist()) if not pf else {8,9}
    ids=[i for i in range(n) if i not in classic];N=len(ids)
    latin=np.stack([(rng.permutation(N)+rng.random(N))/N for _ in range(3)],1)
    coords={i:(LOW+v*(HIGH-LOW)).tolist() for i,v in zip(ids,latin,strict=True)}
    if pf: coords={i:[float((LOW,HIGH)[(i>>j)&1][j]) for j in range(3)] for i in range(8)}
    sigmas=rng.permutation(np.resize([0.,.00025,.0005,.001],n))
    qrel=0;result=[]
    slots={t:[i for i in range(n) if CYCLE[i%10]==t] for t in range(7,11)}
    for i,t in enumerate(tt):
        case=CASES[(i if pf else i//4)%5];seed=base+i;r=np.random.default_rng(seed)
        work=WORK if i in classic else coords[i];classic_relax=(qrel%2==0)
        relax=(sorted(r.uniform(-1.45,-.20,2).tolist()) if not classic_relax else [-.9,-.3]) if case=='relax_large' else []
        if case=='relax_large': qrel+=1
        # Fixed planned ladder (not a replacement for structural labels). Vary
        # intermediate timing/positions without consuming extra corrective bites.
        route=[2,4,6] if r.integers(2)==0 else [3,5,7]
        if t>route[-1]+2: route.append(t-1 if t==10 and route[-1]==7 else route[-1]+2)
        if route[-1]!=t: route.append(t)
        bias=(r.uniform([-3.,-1.5],[2.,1.5])).tolist();bv=np.clip(np.array(work[:2])+bias,LOW[:2],HIGH[:2])
        # Two <=1.25 deg guarded corrections; also bound bias so both are feasible.
        change=bv-work[:2];norm=np.linalg.norm(change)
        if norm>2.5: change*=2.5/norm
        if np.linalg.norm(change)<.10:
            change=np.array([.25 if work[0]<1.75 else -.25,0.])
        bview=np.r_[work[:2]+change,work[2]]
        par=np.array([.4315037568913747,-1.1731600520767103])
        for j in range(2):
            if not LOW[j]<=work[j]+par[j]<=HIGH[j]: par[j]*=-1
        e=dict(split=k,index=i,seed=seed,appearance_seed=seed,guide_band_m=BANDS[i%4],scenario=case,
               sigma_m=float(sigmas[i]),terminal_target_mm=t,target_cycle_slot=slots[t].pop(0),
               planned_prefixes=route,advance_jitter_mm=[float(x) for x in r.uniform(-.06,.06,len(route))],
               ecm_work_ep=work,classic_work=i in classic,extreme_corner=i if pf and i<8 else None,
               imbalance_note='10 indivisible by 4; preflight is not pooled' if pf else None,
               relax_stages_mm=[-1.5,*relax,0.] if relax else [],bias_views=[bview.tolist(),((bview+work)/2).tolist(),work] if case=='view_bias' else [],
               parallax_q=np.r_[work[:2]+par,work[2]].tolist() if case in ('view_bias','occlusion_fixed','occlusion_moving') or case=='nominal' and i%3==0 else None,
               rgbd_seed_base=512*seed,fk_seed_base=512*seed+256)
        result.append(e)
    assert Counter(tt)==Counter(CYCLE*(n//10)) and len(set(x['target_cycle_slot'] for x in result))==n
    return result


def register():
    lock();p=verify_parents();draft=read(parent.PROTO)
    table={k:plan(k) for k in SIZES}
    put(PROTO,dict(id='markerless_stage2_d2_v2_registered',status='REGISTERED_BY_USER',baseline=draft['baseline'],
        s2u1_draft_sha256=DRAFT,s2u1_delivery_manifest_sha256=SIGNED,
        signed_scope='User accepted U1 and authorized only generative offline development collection, conditional on six actual preflight gates. No confirmation, training, calibration or online vision control.',
        parent_sha256=draft['parent_sha256']|p['sha256'],fixture=draft['fixture'],camera=draft['camera'],sheet=draft['sheet'],
        d2=dict(active=True,root=STORE.as_posix(),preflight_root=PFSTORE.as_posix(),splits={k:dict(n=v[0],seed_base=v[1]) for k,v in SIZES.items()},
                target_cycle=CYCLE,slot_assignment='Freeze the target cycle, assign its slots to guide/scenario cells with min/max rounded proportional quotas per split; each split uses complete cycles.',
                holdouts='H1 and H2 permanently denied by this driver. No seed/path resolver.',plan=table),
        sensors='Native simultaneous 70-degree work/review RGB-D, no pre-applied depth noise; sigma per episode; appearance and per-shutter RGBD/FK seeds are domain-disjoint, FK-noised encoder prior only. All truth, ports, motion or obstacle metadata offline only.',
        mechanics='Generated FK commands from live central material row midpoints, registered longitudinal and opposite transverse axes, closed entrance, reversible approach, <=5 closures. Use actual edge scorer only. Keep Port.guard, including low-band exception confined to closed entrance recovery. Its within_envelope(goal) uses min(10, goal+1); dispatch 9 for targets <=9, 10 only on offline target 10; never change predicate. No goal is a measured label.',
        labels='label_full_rows: zero-based material rows with full damage under frozen face/edge predicate. label_partial_rows: damaged material rows excluding full rows, using frozen edge-to-farthest-affected-row mapping. Also record both original farthest row-end scores. Cut front = bilateral station midpoint at independently measured prefix.',
        gate=dict(n=10,workers=4,all_clean_exit=True,zero_ink_and_markers=True,review_trajectory_min={'8':2,'9':2,'10':2},
            relaxation='Each scheduled relax trajectory: four row median loaded-ref minus current chords, pairs (1,22)/(1,14)/(9,22). Initial >0.12mm, strictly decreasing across recovery stops and final |gap|<=0.12mm.',
            camera='All eight physical envelope corners acquired at loaded entrance, complete per-crop signed margins for visible points and full sensor visibility counters; every material/jaw target must project on native HD at those exposures. Cropped-out points never alone fail the gate.',
            safety='All trajectories run to end without monitor, motion, joint, grasp, RCM, tear, collision, purpose or cleanup refusal; complete work/review pairs for reference and every closure. No retry/replacement. On infra/optical/isolation error stop new dispatch immediately.',
            storage_free_bytes=150_000_000_000),hard_stop='S2-U2'))


if __name__=='__main__':
    register()
