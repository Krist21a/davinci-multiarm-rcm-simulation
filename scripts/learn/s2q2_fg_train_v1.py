"""Training-only test of a residual material hypothesis, conditional on the frozen foreground veto."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np

import s2q2_veto_audit_v1 as previous
from s2q2_pipe_v1 import channel


parent,v=previous.parent,previous.v
NAME='s2q2_foreground_train_v1'
OUT=parent.OUT.with_name(NAME)
PROTO=parent.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
LOCK=OUT/'sensor_calls.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
D2=v.q.OUT.with_name('d2_v3')
DSTORE=v.EXT/'markerless_stage2_d2_v3'/'D2_train'
DSPEC=v.ROOT/'config/learn/markerless_stage2_d2_v3_registered.json'
WORKER=v.HERE/'s2q2_fg_optics_v1.py'
SRC=[Path(__file__).resolve(),WORKER,previous.SELF,previous.WORKER,Path(previous.twin.__file__),*parent.SRC]
D2PIN='a094da4f27376cd1be765561d32375a3386629299a57524d78c72977e873c6ac'
LAST='9d113ba6c9e3f5a07db2da56b03b97d35564a241e4c6e7fc3d526dafe3a20650'
WHY='flush_or_foreground_veto'


def inputs(stage):
    outputs={'plan':(PROTO,REG),'replay':(LOCK,),'score':(DEC,MAN)}[stage]
    req=[parent.INDEX,parent.WRITES['trainx'][1],previous.MAN,previous.PARENT,v.q.OUT/'delivery_manifest.json',
         v.q.PROTO,D2/'delivery_manifest.json',DSPEC,REG,PROTO,*outputs]
    if stage=='score':req.append(LOCK)
    caps=v.restrict(v.ROOT,v.EXT,req,outputs,[OUT] if stage=='plan' else [])
    m=v.read(v.CHECK(previous.PARENT,previous.PIN))
    last=v.read(v.CHECK(previous.MAN,LAST));assert last['parent']==previous.PIN
    for p in parent.SRC:v.CHECK(p,m['files'][v.KEY(p)])
    for p in (previous.SELF,previous.WORKER,Path(previous.twin.__file__)):v.CHECK(p,last['files'][v.KEY(p)])
    acq=v.read(v.CHECK(v.q.OUT/'delivery_manifest.json',v.qb.Q1))
    js=v.read(v.CHECK(v.q.PROTO,acq['files'][v.KEY(v.q.PROTO)]))['jobs']
    ix=v.read(v.CHECK(parent.INDEX,m['files'][v.KEY(parent.INDEX)]))['train']
    ls=v.read(v.CHECK(parent.WRITES['trainx'][1],m['files'][v.KEY(parent.WRITES['trainx'][1])]))['rows']
    qs=[(r,s) for r,s in zip(ix,ls,strict=True) if r['set']=='q1' and r['row']==9 and r['band_id']==1]
    assert len(qs)==64 and len({r['pair'] for r,_ in qs})==32
    assert all(js[r['ep']]['split']=='train' and js[r['ep']]['contrast_row']==9 and js[r['ep']]['guide_band_m']==.0005
               and (r['ep'],r['set'])==(s['ep'],s['set']) for r,s in qs)
    dm=v.read(v.CHECK(D2/'delivery_manifest.json',D2PIN))
    ds=v.read(v.CHECK(DSPEC,dm['protocol_sha256']))['d2']['plan']['D2_train']
    jobs=[j for j in ds if j['scenario'] in ('occlusion_fixed','occlusion_moving')]
    assert len(jobs)==64 and all(j['split']=='D2_train' for j in jobs)
    if stage!='plan':
        spec=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert spec['sources']=={v.KEY(p):v.sha(p) for p in SRC} and spec['parents']==[previous.PIN,LAST,D2PIN,v.qb.Q1]
    return caps,acq,qs,dm,jobs


def plan():
    inputs('plan');assert not OUT.exists() and not PROTO.exists();OUT.mkdir()
    v.put(PROTO,dict(parents=[previous.PIN,LAST,D2PIN,v.qb.Q1],sources={v.KEY(p):v.sha(p) for p in SRC},
        stage='Development inventory and one fixed optical hypothesis; no fitting, calibration, Q3, H1/H2 or online use.',
        cohorts='All 32 matched Q1 training row9 band0.0005 families (both endpoints); all 64 fixed/moving occlusion D2_train episodes. In D2 only obstacle-present, closed, postbite review_closed, work_closed_entrance, occlusion_closed. Pair each with its registered same-view uncut reference, explicitly report any pose mismatch. Keep nonveto and earlier refusals in denominators. Primary negatives from row9 clean REVIEW, other REVIEW and WORK reported separately.',
        input='D2 raw depth -> full native-resolution frozen make_stream_rgbd, original sigma and rgbd_seed, then same 512 crop. Q1 stored noisy depth. Pixel process gets uncut/current noisy RGBD and focal only. No scenarios, labels, file IDs, fixed witness coords or native depth in optical algorithm. Do not label a negative from obstacle presence or an apparently clear endpoint.',
        rule='Only enter on the unchanged aperture flush_or_foreground_veto. Retain Q2 midpoint-apex agreement, in-tile ROI, tool veto, and positive bank depth checks. At each actual veto pixel compare its RGB (max channel absolute difference) and depth to EACH bank median using the bank_level support with valid depths. Divide by within-bank 95th percentiles of those absolute deviations (floors 2/255 and 0.5 mm); take max across modalities then min across banks. All trigger pixels must have score <=1 to emit PARTIAL, else UNKNOWN. No CLEAN output, certificate, threshold tuning, or use of veto absence as evidence.',
        attribution='Freeze calls, refusal reasons and coordinates before accessing geometry. Check independent prefix/farthest from baseline and actual edges. Confirm residual only if all trigger pixels agree with nearest alive central triangle (col 11, row prefix+1) to 1.5 mm and endpoint spans exactly that partial row. Confirm sphere only by first positive intersection with registered 2 mm radius sphere and native depth agreement <=1.5 mm, sphere front strictly nearer than any sheet triangle by >1.5 mm. Confirm ordinary sheet for clean endpoints if all triggers match visible non-residual sheet; keep separate from foreign occluders. Mixed, unidentifiable and other structural states explicitly unassigned.',
        coverage='Count matched control eligibility by independently clean structural state and SAME optical veto. At least two distinct Q1 positive families, two distinct D2 episodes of clean row9 REVIEW confirmed sphere and two different HD positive trigger positions to interpret ordinary-foreground discrimination beyond fixed pixels. No WORK substitution or counting multiple frames as independent episodes. With coverage require >=80% recognized confirmed positives and ZERO PARTIAL calls on all confirmed clean controls to justify only fresh development. If coverage or rule fails, do not deploy or open Q3.',
        holdout_access=False,no_M7=True,online_attempts=0,new_simulation_episodes=0))
    v.put(REG,dict(protocol=v.sha(PROTO),parents=[previous.PIN,LAST,D2PIN,v.qb.Q1]))


def d2frames(caps,dm,jobs):
    for j in jobs:
        i=j['index'];base=f'ep{i:05d}';p=D2/'D2_train'/(base+'.json');caps.add(p)
        rec=v.read(v.CHECK(p,dm['sha256'][v.KEY(p)]))
        assert rec['episode']==j and rec['attempt']==1 and rec['outcome']=='complete' and rec['ports_free'] and rec['simulator_exited']
        fs=rec['frames'];assert all(f['name']==f'frame_{n:03d}.npz' for n,f in enumerate(fs))
        assert (fs[0]['role'],fs[1]['role'])==('loaded_ref','review_closed_ref')
        frames=[f for f in fs if f['role'] in ('review_closed','work_closed_entrance','occlusion_closed') and f['obstacle_step'] is not None]
        assert frames and all(f['closed'] and f['closures']>0 and f['at_entrance'] for f in frames)
        yield j,rec,fs,frames,DSTORE/base


def packet(caps,folder,f):
    p=folder/f['name'];caps.add(p);return np.load(v.CHECK(p,f['sha256']),allow_pickle=False)


def sensor(caps,folder,f,j):
    with packet(caps,folder,f) as z:
        k=z['hd_intrinsics'];R=z['hd_cam_R'];t=z['hd_cam_t']
        im,d,_=previous.twin.make_stream_rgbd(z['hd_rgb'],z['hd_depth'],k,j['sigma_m'],f['rgbd_seed'])
    assert im.shape==(960,1280,3) and d.shape==im.shape[:2] and im.dtype==np.uint8 and d.dtype==np.float32
    return (im[224:736,384:896].copy(),d[224:736,384:896].copy()),k,R,t


def replay():
    caps,acq,qs,dm,jobs=inputs('replay');rows=[]
    with channel(v.optical.PY,WORKER) as request:
        for r,s in qs:
            f,imgs,hashes=parent.pixels_for(caps,acq,r);assert s['shas']==hashes
            w=request(f,[imgs[0],imgs[2]])
            assert s['reasons'][0]==(None if w['reason'] is None else 'aperture:'+w['reason'])
            rows.append(dict(src='Q1',ep=r['ep'],role='review_closed',exposure='sensor_009.npz',sha=hashes[1],ref=hashes[2],**w))
        for n,(j,_,fs,frames,folder) in enumerate(d2frames(caps,dm,jobs),1):
            refs={}
            for f in frames:
                ref=fs[int(f['role']=='review_closed')]
                if ref['name'] not in refs:refs[ref['name']]=sensor(caps,folder,ref,j)
                a,k,R,t=refs[ref['name']];b,kb,Rb,tb=sensor(caps,folder,f,j)
                ok=(np.array_equal(k,kb) and np.allclose(R,Rb,atol=1e-7,rtol=0) and np.allclose(t,tb,atol=1e-7,rtol=0))
                w=request(k[2],[a,b]) if ok else dict(call='UNKNOWN',reason='pose_mismatch',xy=[],features=[])
                rows.append(dict(src='D2',ep=j['index'],role=f['role'],exposure=f['name'],sha=f['sha256'],ref=ref['sha256'],**w))
            if n%16==0:print('D2 train',n,'of',len(jobs),flush=True)
    v.put(LOCK,dict(protocol=v.sha(PROTO),rows=rows,worker_exited=True))


def sphere_depth(uv,center,k):
    ray=np.r_[(k[:2]*.5-uv-.5)/k[2],1.]
    aa=ray@ray;bb=ray@center;disc=bb*bb-aa*(center@center-.002**2)
    if disc<0:return np.inf
    front=(bb-np.sqrt(disc))/aa
    return front if front>0 else np.inf


def tag(row,nodes,edges,R,t,k,raw,baseline,center):
    dm=baseline.score(edges);pre,far=dm['prefix_rows'],dm['farthest_partial_row_end']
    state='clean' if pre==far and pre>0 else 'partial' if far==pre+1 else 'other'
    assert (row['reason']==WHY)==bool(row['xy'])
    geo=[]
    for x,y in row['xy']:
        uv=np.array([x+384,y+224]);native=float(raw[uv[1],uv[0]]);assert native>0
        sheet,face=previous.hit(uv,nodes,edges,R,t,k)
        sph=sphere_depth(uv,center,k) if center is not None else np.inf
        if abs(sph-native)<=.0015 and sph+.0015<sheet:kind='sphere'
        elif face is not None and abs(sheet-native)<=.0015 and sheet+.0015<sph:
            kind='residual' if state=='partial' and face[:2]==(pre+1,11) else 'ordinary_sheet'
        else:kind='unresolved'
        geo.append(dict(tag=kind,face=face,sheet_mm=float(sheet*1000) if np.isfinite(sheet) else None,
            sphere_mm=float(sph*1000) if np.isfinite(sph) else None,native_mm=native*1000))
    tags={r['tag'] for r in geo}
    group='residual' if state=='partial' and tags=={'residual'} else (
        next(iter(tags)) if state=='clean' and tags in ({'sphere'},{'ordinary_sheet'}) else 'mixed_or_other')
    return dict(state=state,prefix=pre,farthest=far,hits=geo,group=group)


def score():
    caps,acq,qs,dm,jobs=inputs('score');locked=v.read(LOCK)
    assert locked['protocol']==v.sha(PROTO) and locked['worker_exited']
    rows=locked['rows'];lookup={(r['src'],r['ep'],r['exposure']):r for r in rows};assert len(lookup)==len(rows)
    evidence=[]
    for r,_ in qs:
        z=lookup.pop(('Q1',r['ep'],'sensor_009.npz'))
        if z['reason']!=WHY:continue
        folder,rec=v.input_receipt(caps,acq,r);p=folder/'packet_hashes.json';caps.add(p)
        refs=v.read(v.CHECK(p,rec['packets']));p=folder/'sensors.json';caps.add(p);f=v.read(v.CHECK(p,rec['sensors']))[9]
        assert z['sha']==f['sha256']==r['current'];p=folder/f['file'];caps.add(p)
        with np.load(v.CHECK(p,z['sha']),allow_pickle=False) as a:raw=a['native_depth'];k=a['K']
        def geom(i):
            ref=refs[i];assert ref['scorer']==f'scorer/edges_{i:03d}.npz'
            p=folder/ref['scorer'];caps.add(p);return np.load(v.CHECK(p,ref['scorer_sha256']),allow_pickle=False)
        with geom(0) as a:baseline=v.DamageBaseline(a['edges'])
        with geom(9) as a:truth=tag(z,a['nodes'],a['edges'],np.asarray(f['R']),np.asarray(f['t']),k,raw,baseline,None)
        assert r['class']==truth['state'];evidence.append(dict(z,family=r['family'],**truth))
    for j,rec,fs,frames,folder in d2frames(caps,dm,jobs):
        base=None
        for f in frames:
            z=lookup.pop(('D2',j['index'],f['name']));assert z['sha']==f['sha256'] and z['role']==f['role']
            if z['reason']!=WHY:continue
            if base is None:
                with packet(caps,folder,fs[0]) as a:base=v.DamageBaseline(a['label_tissue_alive'])
            with packet(caps,folder,f) as a:
                R=a['hd_cam_R'];t=a['hd_cam_t'];center=(np.asarray(rec['obstacle_positions'][f['obstacle_step']]['position'])-t)@R
                truth=tag(z,a['label_nodes'],a['label_tissue_alive'],R,t,a['hd_intrinsics'],a['hd_depth'],base,center)
                assert (truth['prefix'],truth['farthest'])==(int(a['label_prefix_mm']),int(a['label_farthest_partial_row_end']))
            evidence.append(dict(z,**truth))
    assert not lookup and len(evidence)==sum(r['reason']==WHY for r in rows)
    assert all(r['call']=='UNKNOWN' or (r['call']=='PARTIAL' and r['reason']==WHY) for r in rows)
    pos=[r for r in evidence if r['src']=='Q1' and r['group']=='residual']
    neg=[r for r in evidence if r['src']=='D2' and r['group']=='sphere' and r['role']=='review_closed' and r['prefix']==9]
    positions={tuple(pt) for r in pos for pt in r['xy']}
    counts=dict(positive_families=len({r['family'] for r in pos}),positive_calls=sum(r['call']=='PARTIAL' for r in pos),
        distinct_positive_pixels=len(positions),primary_negative_episodes=len({r['ep'] for r in neg}),
        false_partial_confirmed_clean=sum(r['call']=='PARTIAL' and r['state']=='clean' for r in evidence))
    coverage=counts['positive_families']>=2 and counts['primary_negative_episodes']>=2 and len(positions)>=2
    signal=coverage and counts['positive_calls']>=.8*len(pos) and counts['false_partial_confirmed_clean']==0
    status='FG_TRAIN_SIGNAL_ONLY' if signal else 'FG_TRAIN_RULE_NOT_SUPPORTED' if coverage else 'FG_TRAIN_INCONCLUSIVE_COVERAGE'
    report=defaultdict(Counter)
    for r in rows:report[r['src']+':'+r['role']][r['reason'] or 'aperture_pass']+=1
    cleanup=v.q.p1.process_check();assert cleanup['ok']
    v.put(DEC,dict(status=status,counts=counts,frames=len(rows),report={k:dict(d) for k,d in report.items()},
        evidence=evidence,protocol=v.sha(PROTO),prediction_lock=v.sha(LOCK),coverage=coverage,eligible_for_fresh_development=signal,
        online_attempts=0,calibration_access=False,evaluation_access=False,holdout_access=False,no_M7=True,cleanup=cleanup))
    v.put(MAN,dict(status=status,parents=[previous.PIN,LAST,D2PIN,v.qb.Q1],files={v.KEY(p):v.sha(p) for p in (*SRC,PROTO,REG,LOCK,DEC)}))
    print(status,counts,v.sha(MAN),flush=True)


if __name__=='__main__':{'plan':plan,'replay':replay,'score':score}[sys.argv[1]]()
