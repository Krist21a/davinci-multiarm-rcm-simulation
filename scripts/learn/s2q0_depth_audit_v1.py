"""Q0: recover missing diagnostic fields, then account for saved depth validity offline."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

import render_twin_unprinted as twin
import s2o1_local_v1_5 as e
from s2o1_local_pipe_v1_5 import channel
from s2o1_local_regions_v1_5 import points, sample


PIN='42fdd2a21af154164aceefcae36c092cff5e1ba84c9bcefbe835518ac537add9'
RENDER='c9353d12cde320f1338193ea071230551f90077598eb4eb83f4a1db0f915dc3f'
NAME='s2q0_depth_audit_v1'
OUT=e.OUT.with_name(NAME)
PROTO=e.PROTO.with_name(NAME+'.json')
MAN=e.OUT/'delivery_manifest.json'
WORKER=e.HERE/'s2q0_optics_v1.py'
SOURCE=[Path(__file__).resolve(),WORKER,Path(twin.__file__),*e.SRC]
FILES={'plan':(PROTO,OUT/'registration.json'),'recover':(OUT/'coordinate_lock.json',),
       'attribute':(OUT/'decision.json',OUT/'delivery_manifest.json')}
# P1c uses four parallel slots per wave; this is the registered first band in all 16 waves.
IDS=tuple(range(0,64,4))
CHECK,KEY,sha,read,put=e.CHECK,e.KEY,e.sha,e.read,e.put


def start(mode):
    reads=[MAN,e.d.MAN,e.d.parent.PROTO,*FILES['plan'],*FILES[mode]]
    if mode!='plan':reads.extend((e.P/'scan_receipt.json',e.OUT/'localizations.json'))
    if mode=='attribute':reads.extend(FILES['recover'])
    allow=e.d.restrict(e.ROOT,e.EXT,reads,FILES[mode],[OUT] if mode=='plan' else [])
    m=read(CHECK(MAN,PIN));c=read(CHECK(e.d.MAN,m['p1c']))
    assert m['p1c']==e.d.PIN and m['status']=='P1E_INCONCLUSIVE_LOCAL_COVERAGE'
    for p in e.SRC:CHECK(p,m['files'][KEY(p)])
    CHECK(Path(twin.__file__),RENDER)
    jobs=e.d.sealed(c,e.d.parent.PROTO)['jobs']
    assert tuple(j['index'] for j in jobs if j['guide_band_m']==.0001)==IDS
    if mode!='plan':
        reg=read(OUT/'registration.json');spec=read(CHECK(PROTO,reg['protocol']))
        assert spec['sources']=={KEY(p):sha(p) for p in SOURCE} and reg['parent']==spec['parent']==PIN
    return allow,m,c


def plan():
    _,m,_=start('plan')
    assert not OUT.exists() and not PROTO.exists()
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=e.ROOT,text=True).strip()
    OUT.mkdir()
    put(PROTO,dict(stage='Q0 diagnostic only: all 16 previously released band 0 episodes',parent=PIN,
        head=head,historical_head=m['head'],sources={KEY(p):sha(p) for p in SOURCE},ids=IDS,
        worker='Same isolated P1e FP32 weights, identical decision function. Return current lip heat midpoint as a diagnostic candidate only when visible; also count valid measured depth in each shutter and their intersection at the same absolute pixel centers. Never manufacture a position for an invisible heatmap or treat a refused candidate as a fix.',
        recovery='Send only RGB, noisy depth (1,7,9 REVIEW) and focal. Compare valid/reason/old meta for every member to sealed P1e, require all 16 old endpoint_depth_support refusals and common=0. Lock coordinates and counts before accessing native depth.',
        attribution='Same 49 pixel disk in current crop -> add [384,224] for native frame. Offline only, no labels or poses to the localizer. At frozen renderer return observe base_valid, specular_drop, jump, grazing_drop. sigma=0: noise perturbs depth magnitudes only AFTER mask computation. Require regenerated mask equals stored depth>0 over each entire HD frame. Report inclusive cause bits plus mutually exclusive combinations, including pixels outside the renderer depth range. No imputation, classifier, new seed, motion or change to any historical artifact.',
        outcome='Split zero common support into absent both, absent previous only, absent current only, or disjoint nonempty. Presence of a dropout condition is a deterministic property of this renderer and these pixels, not evidence of underlying material class.',
        online_attempts=0,holdout_access=False,no_M7=True))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),parent=PIN,head=head))


def packets(allow,c,i):
    scan=e.d.sealed(c,e.P/'scan_receipt.json');r=scan['attempts'][i]
    assert r['index']==i and r['outcome']=='complete' and r['frames']==10 and r['attempt']==1
    folder=e.d.parent.STORE/f'ep{i:03d}';receipt=folder/'receipt.json';idx=folder/'sensors.json'
    allow.update((idx,receipt));rec=read(CHECK(receipt,c['receipts'][str(i)]))
    assert all(r[k]==v for k,v in rec.items()) and r['receipt_sha']==c['receipts'][str(i)]
    fs=read(CHECK(idx,rec['sensors']));a,b=e.d.review_pair(fs);frames=(fs[1],a,b)
    for f in frames:
        assert np.array_equal(f['K'],b['K']) and all(np.allclose(f[k],b[k],atol=1e-7,rtol=0) for k in ('R','t'))
        allow.add(folder/f['file'])
    return folder,frames


def recover():
    allow,m,c=start('recover');old=e.d.sealed(m,e.OUT/'localizations.json')['rows'];rows=[]
    with channel(e.PY,WORKER) as request:
        for i in IDS:
            folder,frames=packets(allow,c,i);imgs=[]
            for f in frames:
                im,z=e.d.algorithm.pixels(folder,f);imgs.append((im[224:736,384:896],z[224:736,384:896]))
            ans=request(frames[-1]['K'][2],imgs);diag=ans.pop('diagnostic');prior=old[i]
            assert prior['ep']==i and [f['sha256'] for f in frames]==prior['packets']
            assert ans=={k:prior[k] for k in ('valid','reason','meta')}
            assert not ans['valid'] and ans['reason']=='endpoint_depth_support' and ans['meta']['common_depth']==diag['common']==0
            center=diag['heat_candidate_crop_xy'];assert np.shape(center)==(2,) and np.isfinite(center).all()
            rows.append(dict(ep=i,reason=ans['reason'],diagnostic=diag,packets=prior['packets']))
    put(OUT/'coordinate_lock.json',dict(protocol=sha(PROTO),worker_exited=True,rows=rows))


def masks(im,z,k):
    # Observe the frozen implementation, rather than duplicating its geometric tests.
    saved={};func=twin.make_stream_rgbd
    def local(frame,event,arg):
        if event=='return':
            for name in ('base_valid','specular_drop','jump','grazing_drop'):
                saved[name]=frame.f_locals[name]
        return local
    def trace(frame,event,arg):
        return local if frame.f_code is func.__code__ else None
    prior=sys.gettrace();assert prior is None
    try:
        sys.settrace(trace)
        _,_,valid=func(im,z,k,0.,0)
    finally:sys.settrace(prior)
    return saved,valid


def frame_counts(path,f,uv):
    with np.load(CHECK(path,f['sha256']),allow_pickle=False) as z:
        assert set(z.files)=={'rgb','depth','native_depth','K'} and np.array_equal(f['K'],z['K'])
        im,native,actual=z['rgb'],z['native_depth'],z['depth']
    reasons,valid=masks(im,native,f['K'])
    assert np.array_equal(valid,actual>0)
    reasons['native_invalid']=~reasons.pop('base_valid')
    at={k:sample(a,uv) for k,a in reasons.items()};combos=Counter()
    for j in range(len(uv)):
        key='+'.join(k for k,v in sorted(at.items()) if v[j]) or 'kept'
        combos[key]+=1
    keep=sample(valid,uv);base=~at['native_invalid']
    assert len(uv)==49 and sum(combos.values())==49 and combos['kept']==keep.sum()
    report=dict(serial=f['serial'],packet=f['sha256'],native_in_range=int(base.sum()),noisy_valid=int(keep.sum()),
        inclusive={k:int(v.sum()) for k,v in at.items()},exclusive=dict(combos),full_frame_mask_identical=True)
    return report,base,keep


def attribute():
    allow,_,c=start('attribute')
    lock=read(OUT/'coordinate_lock.json');assert lock['protocol']==sha(PROTO) and lock['worker_exited']
    assert [r['ep'] for r in lock['rows']]==list(IDS)
    rows=[];groups=Counter();totals=[Counter(),Counter()]
    for r in lock['rows']:
        folder,frames=packets(allow,c,r['ep']);assert [f['sha256'] for f in frames]==r['packets']
        diag=r['diagnostic'];uv=points(diag['heat_candidate_crop_xy'])+[384,224]
        a,b=[frame_counts(folder/f['file'],f,uv) for f in frames[1:]]
        n7,n9,inter=int(a[2].sum()),int(b[2].sum()),int((a[2]&b[2]).sum())
        assert (n7,n9,inter)==(diag['depth7'],diag['depth9'],diag['common']) and inter==0
        group=('absent_both' if n7==n9==0 else 'absent_previous_only' if not n7 else
               'absent_current_only' if not n9 else 'disjoint_nonempty')
        groups[group]+=1
        for t,v in zip(totals,(a,b),strict=True):t.update(v[0]['exclusive'])
        rows.append(dict(ep=r['ep'],candidate_native_xy=(np.asarray(diag['heat_candidate_crop_xy'])+[384,224]).tolist(),
            group=group,native_common=int((a[1]&b[1]).sum()),noisy_common=inter,frames=[a[0],b[0]]))
    proc=e.d.parent.process_check();assert proc['ok']
    put(OUT/'decision.json',dict(status='Q0_DIAGNOSTIC_COMPLETE',protocol=sha(PROTO),coordinate_lock=sha(OUT/'coordinate_lock.json'),
        episodes=len(rows),matched_P1e_refusals=len(rows),zero_intersection_breakdown=dict(groups),
        exclusive_pixel_counts_by_frame=[dict(t) for t in totals],rows=rows,cleanup=proc,
        no_M7=True,holdout_access=False,new_simulation_episodes=0,P1_qualified=False))
    files=[*SOURCE,*FILES['plan'],*FILES['recover'],OUT/'decision.json']
    put(OUT/'delivery_manifest.json',dict(parent=PIN,files={KEY(p):sha(p) for p in files},no_M7=True,holdout_access=False))
    print(dict(groups),sha(OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    {'plan':plan,'recover':recover,'attribute':attribute}[sys.argv[1]]()
