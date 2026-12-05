"""P1e retrospective paired endpoint-minus-bank diagnostic. Never an actuator input."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

import s2o1_temporal_v1_4 as d
from s2o1_local_pipe_v1_5 import channel


ROOT,EXT=d.ROOT,d.EXT
P,D=d.P,d.OUT
NAME='s2o1_local_signal_v1_5'
OUT=P.with_name(NAME)
PROTO=d.PROTO.with_name(NAME+'.json')
PIN='b64b457708fba2dd7e74a173126406c69cdd17b614bcaa2f5420691f3c7f2e98'
MAN=D/'delivery_manifest.json'
PY=ROOT/'.venv-learn/Scripts/python.exe'
HERE=Path(__file__).resolve().parent
WORKER=HERE/'s2o1_local_optics_v1_5.py'
SRC=[Path(__file__),WORKER,HERE/'s2o1_local_regions_v1_5.py',HERE/'s2o1_local_pipe_v1_5.py',Path(d.__file__),d.IO,
     *[HERE/n for n in ('s2c_optical_assets_v1.py','s2c_online_perception_v1.py','s2u3b_slit_net_v5.py',
                         'slit_lip_track_net_v4.py','detector_v4_1.py','s2u3b1_slit_reader_v5_1.py','s1b_reader_v4_1.py','s1b_reader_v3_1.py')]]
BUNDLE=ROOT/'validation/task/markerless_stage2_v1/s2c_closed_loop_v1/optical_deployment.json'
ASSET=EXT/'markerless_stage2_models_v1/u3b/slit_v5_hd.pt'
NET_PIN='e5c9667fca05f788a09df59a4006850818f973bf10ace7e9a103c410df32216a'
HEADS=('contrast','endpoint','banks')
CHECK,KEY,read,put,sha=d.CHECK,d.KEY,d.read,d.put,d.sha
STAGES={
    'plan':(PROTO,OUT/'registration.json'),
    'extract':(OUT/'patches.npz',OUT/'localizations.json'),
    'fit':(OUT/'heads.npz',OUT/'fit_receipt.json'),
    'predict':(OUT/'predictions.json',),
    'score':(OUT/'decision.json',OUT/'delivery_manifest.json'),
}
NEED={
    'plan':(BUNDLE,ASSET),
    'extract':(P/'scan_receipt.json',),
    'fit':(*STAGES['extract'],P/'development_fit.json'),
    'predict':(*STAGES['extract'],*STAGES['fit']),
    'score':(*STAGES['extract'],*STAGES['fit'],*STAGES['predict'],P/'decision.json',P/'development_fit.json',
             D/'decision.json',D/'predictions.json'),
}


def start(mode):
    allow=d.restrict(ROOT,EXT,[MAN,d.MAN,*STAGES['plan'],*STAGES[mode],*NEED[mode]],STAGES[mode],[OUT] if mode=='plan' else [])
    m=read(CHECK(MAN,PIN));c=read(CHECK(d.MAN,d.PIN))
    assert m['parent']==d.PIN and m['status']=='P1D_TEMPORAL_PROBE_NOT_QUALIFIED' and m['no_M7'] and not m['holdout_access']
    CHECK(Path(d.__file__),m['files'][KEY(Path(d.__file__))]);CHECK(d.IO,m['files'][KEY(d.IO)])
    if mode!='plan':
        reg=read(OUT/'registration.json');s=read(CHECK(PROTO,reg['protocol']))
        assert reg['parent']==s['parent']==PIN and s['sources']=={KEY(p):sha(p) for p in SRC}
    return allow,m,c


def plan():
    _,m,_=start('plan')
    assert not OUT.exists() and not PROTO.exists()
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();assert head==m['head']
    asset=read(CHECK(BUNDLE,'d29fc259917afd3376565f631a110f292dc032f8bbeb495e5f77e0b6a5a87690'))['assets']['slit']
    assert Path(asset['path'])==ASSET and asset['sha256']==NET_PIN
    CHECK(ASSET,NET_PIN);assert all(b'\r' not in p.read_bytes() for p in SRC[:4])
    OUT.mkdir()
    put(PROTO,dict(stage='P1e: optical endpoint vs adjacent apparent uncut bank controls, released development only',
        parent=PIN,p1c=d.PIN,head=head,sources={KEY(p):sha(p) for p in SRC},slit_asset=asset,
        input='All 64 sealed P1c episode indices, original split and pairs. REVIEW 1 only as frozen slit network context, 7 and 9 as temporal contrast. Verify receipt/index/packet hashes and same camera. Isolated optical subprocess gets only three 512x512 measured RGB/noisy-depth crops and focal via pipe. No paths, scorer, guides, other episode, native depth values, old outputs or labels. Strict FP32 frozen HD slit network; never issue or require a READ certificate.',
        location='Current soft-heat lip midpoint, verified by frozen aperture/foreground and lips-to-apex <=6*f/457.2 px. Directed longitudinal axis from ordered visible bilateral bank stations, span >=4 indexed rows and >=8 px; side signed by predicted bank ordering. Disk radius 4 px (49 centers). Same pixel coordinates across frames, not material tracking. Current and prior tiles must contain the disk, no predicted tool in either; >=5 valid depth pairs at endpoint.',
        controls='Equal disks on both banks 10..24 px along oriented transverse axis with longitudinal offsets 0,+/-2,+/-4. Choose nearest supported center, ordered by squared offset, transverse then signed longitudinal offset. Each disk needs >=30/49 same-bank pixels in both images, no predicted slit or tool pixel and >=25/49 common valid depth. Optical control patches are not structural labels. No search by measured change; no fallback. Record UNKNOWN and cause on ordinary visibility/support failures; malformed packets/infrastructure hard-stop.',
        measurement='Per corresponding pixel fourth minus third RGB/255 and clipped noisy depth change (+/-3mm)/3; invalid common depth encoded 0. Primary contrast = endpoint minus mean bilateral controls, same local pixel offsets. Two prespecified descriptive comparators endpoint alone and mean controls alone. Raw RGB/depth mean absolute temporal changes per region and matched partial-vs-clean patch separation vs bilateral control separation reported separately. No crop origin/geometry or availability predictors.',
        fit='Use original 15 fit-family pairs, only pairs with both optical measurements. Coverage requires >=2 usable pairs per band in fit AND check. Minimum 2 pairs to fit numerically; otherwise all predictions UNKNOWN. All three heads use same P1d fit formula/zero threshold and top 128 of 196 patch channels. No sweeping or head selection.',
        gate='Primary contrast only: all four bands must meet coverage and >=80% partial and clean recall on BOTH all original check episodes and original matched check members. UNKNOWN is not correct; never remove it from the 32 check episodes/15 pairs. Fit/check families immutable. Auxiliary heads, conditional accuracy, pair separation and ordering cannot confer a pass.',
        outcome='Insufficient optical coverage -> P1E_INCONCLUSIVE_LOCAL_COVERAGE; covered but rates fail -> P1E_LOCAL_PROBE_NOT_QUALIFIED; pass -> P1E_RETROSPECTIVE_CANDIDATE_ONLY. Even a pass requires new preregistered families; never independent qualification or a justification for fixture replacement. No post-result changes.',
        no_M7=True,holdout_access=False,online_attempts=0,new_simulation_episodes=0))
    put(OUT/'registration.json',dict(parent=PIN,protocol=sha(PROTO),head=head))


def extract():
    allow,_,c=start('extract');scan=d.sealed(c,P/'scan_receipt.json')
    assert scan['complete']==len(scan['attempts'])==64 and scan['unattempted']==0
    xs=np.full((64,3,49,4),np.nan,np.float32);rows=[]
    with channel(PY,WORKER) as request:
        for i,r in enumerate(scan['attempts']):
            assert (r['index'],r['frames'],r['outcome'],r['attempt'],r['returncode'])==(i,10,'complete',1,0)
            folder=d.parent.STORE/f'ep{i:03d}';receipt=folder/'receipt.json';idx=folder/'sensors.json'
            allow.update((receipt,idx));rec=read(CHECK(receipt,c['receipts'][str(i)]))
            assert r['receipt_sha']==c['receipts'][str(i)] and all(r[k]==v for k,v in rec.items())
            fs=read(CHECK(idx,rec['sensors']));prev,now=d.review_pair(fs);uncut=fs[1]
            assert np.array_equal(uncut['K'],now['K']) and all(np.allclose(uncut[k],now[k],atol=1e-7,rtol=0) for k in ('R','t'))
            imgs=[];frames=(uncut,prev,now)
            for f in frames:
                allow.add(folder/f['file']);im,z=d.algorithm.pixels(folder,f)
                imgs.append((im[224:736,384:896],z[224:736,384:896]))
            v=request(now['K'][2],imgs)
            if v['valid']:
                patches=np.asarray(v.pop('patches'),np.float32);assert patches.shape==(3,49,4) and np.isfinite(patches).all()
                xs[i]=patches
            else:assert type(v['reason']) is str and 'patches' not in v
            rows.append(dict(v,ep=i,sensor_index=rec['sensors'],packets=[f['sha256'] for f in frames]))
    with (OUT/'patches.npz').open('xb') as fp:np.savez_compressed(fp,patches=xs)
    put(OUT/'localizations.json',dict(protocol=sha(PROTO),patches=sha(OUT/'patches.npz'),rows=rows,worker_exited=True))


def inputs():
    lock=read(OUT/'localizations.json');rs=lock['rows']
    assert lock['protocol']==sha(PROTO) and lock['worker_exited'] and [r['ep'] for r in rs]==list(range(64))
    with np.load(CHECK(OUT/'patches.npz',lock['patches']),allow_pickle=False) as z:x=z['patches']
    valid=np.array([r['valid'] for r in rs],bool)
    assert x.shape==(64,3,49,4) and np.isfinite(x[valid]).all() and np.isnan(x[~valid]).all()
    return x,valid,rs


def vectors(x):
    left_right=(x[:,1]+x[:,2])/2
    return {h:a.reshape(len(x),-1) for h,a in zip(HEADS,(x[:,0]-left_right,x[:,0],left_right),strict=True)}


def fit():
    _,_,c=start('fit');x,v,_=inputs();src=d.sealed(c,P/'development_fit.json')
    ps=src['pairs'];assert src['fitted'] and len(ps)==15
    assert all(p['split']=='fit' and p['group'] in (0,3,4,7) and p['partial']//8==p['group']==p['clean']//8 for p in ps)
    keep=[p for p in ps if v[p['partial']] and v[p['clean']]]
    params={}
    if len(keep)>=2:
        for h,values in vectors(x).items():
            a=values[[p['partial'] for p in keep]].astype(float);b=values[[p['clean'] for p in keep]].astype(float)
            diff=a.mean(0)-b.mean(0);var=(a.var(0)+b.var(0))/2+.02**2
            ids=np.argsort(-abs(diff)/np.sqrt(var),kind='stable')[:128]
            params[h+'_ids']=ids;params[h+'_mid']=(a.mean(0)+b.mean(0))[ids]/2;params[h+'_w']=(diff/var)[ids]
    with (OUT/'heads.npz').open('xb') as fp:np.savez(fp,**params)
    put(OUT/'fit_receipt.json',dict(protocol=sha(PROTO),lock=sha(OUT/'localizations.json'),heads=sha(OUT/'heads.npz'),
        original=ps,used=keep,fitted=bool(params)))


def predict():
    start('predict');meta=read(OUT/'fit_receipt.json')
    CHECK(OUT/'localizations.json',meta['lock']);x,valid,_=inputs();scores={}
    with np.load(CHECK(OUT/'heads.npz',meta['heads']),allow_pickle=False) as z:
        for h,a in vectors(x).items():
            scores[h]=[None]*64
            if meta['fitted']:
                y=(a[valid][:,z[h+'_ids']]-z[h+'_mid'])@z[h+'_w'];assert np.isfinite(y).all()
                for i,value in zip(np.flatnonzero(valid),y,strict=True):scores[h][i]=float(value)
    put(OUT/'predictions.json',dict(protocol=sha(PROTO),fit=sha(OUT/'fit_receipt.json'),scores=scores))


def metrics(rs,y):
    out={}
    for cls in ('partial','clean'):
        vals=[y[r['ep']] for r in rs if r['cls']==cls];unknown=vals.count(None)
        ok=sum((val>=0)==(cls=='partial') for val in vals if val is not None)
        out[cls]=dict(n=len(vals),correct=ok,unknown=unknown,wrong=len(vals)-ok-unknown)
    return out


def strength(a):
    return np.stack((np.abs(a[...,:3]).mean(axis=(-2,-1))*255,np.abs(a[...,3]).mean(axis=-1)*3),axis=-1)


def diagnostics(ps,rows,x,v):
    usable=[p for p in ps if v[p['partial']] and v[p['clean']]]
    ids=[r['ep'] for r in rows if v[r['ep']]]
    if not ids:return dict(episodes=0,usable_pairs=0)
    mags=strength(x[ids])
    out=dict(episodes=len(ids),usable_pairs=len(usable),median_temporal_mean_abs=np.median(mags,axis=0).tolist())
    if usable:
        deltas=strength(np.stack([x[p['partial']]-x[p['clean']] for p in usable]))
        excess=deltas[:,0]-deltas[:,1:].mean(axis=1)
        out.update(median_matched_separation=np.median(deltas,axis=0).tolist(),
                   median_endpoint_excess=np.median(excess,axis=0).tolist(),
                   endpoint_stronger_pairs=(excess>0).sum(0).tolist())
    return out


def score():
    _,m,c=start('score');pred=read(OUT/'predictions.json');meta=read(CHECK(OUT/'fit_receipt.json',pred['fit']))
    assert meta['protocol']==pred['protocol']==sha(PROTO)
    CHECK(OUT/'localizations.json',meta['lock']);CHECK(OUT/'heads.npz',meta['heads']);x,v,loc=inputs()
    dec=d.sealed(c,P/'decision.json');assert meta['original']==d.sealed(c,P/'development_fit.json')['pairs']
    baseline=d.sealed(m,D/'decision.json');bp=d.sealed(m,D/'predictions.json')['scores']
    rows=[r for r in dec['curve'] if r['row']==9 and r['split']=='check'];ps=[p for p in dec['pairs'] if p['split']=='check']
    assert len(rows)==32 and len(ps)==15 and {r['group'] for r in rows}=={1,2,5,6}
    scores=pred['scores'];assert set(scores)==set(HEADS)
    for y in scores.values():
        assert len(y)==64 and all((a is not None)==bool(v[i] and meta['fitted']) for i,a in enumerate(y))
    strata=[];coverage=accurate=True
    for b in range(4):
        rs=[r for r in rows if r['band']==b];pairs=[p for p in ps if p['band']==b]
        matched={p[k] for p in pairs for k in ('partial','clean')};ms=[r for r in rs if r['ep'] in matched]
        nfit=sum(p['band']==b for p in meta['used']);ncheck=sum(bool(v[p['partial']] and v[p['clean']]) for p in pairs)
        tables={h:dict(all=metrics(rs,y),matched=metrics(ms,y)) for h,y in scores.items()}
        gate=all(t['n'] and 5*t['correct']>=4*t['n'] for side in tables['contrast'].values() for t in side.values())
        coverage &= min(nfit,ncheck)>=2;accurate &= gate
        prior=d.table(rs,bp);assert prior==baseline['strata'][b]['all_B']
        strata.append(dict(band=baseline['strata'][b]['band'],fit_pairs=nfit,usable_check_pairs=ncheck,
            measured_check=sum(bool(v[r['ep']]) for r in rs),all_check=len(rs),rates_pass=bool(gate),
            tables=tables,P1d=prior,local_signal=diagnostics(pairs,rs,x,v)))
    status=('P1E_INCONCLUSIVE_LOCAL_COVERAGE' if not coverage else
        'P1E_LOCAL_PROBE_NOT_QUALIFIED' if not accurate else 'P1E_RETROSPECTIVE_CANDIDATE_ONLY')
    report=dict(status=status,protocol=sha(PROTO),parent=PIN,p1c=d.PIN,inputs_verified=192,
        localized_all=int(v.sum()),localized_check=sum(bool(v[r['ep']]) for r in rows),check_episodes=len(rows),
        fit_pairs=len(meta['used']),original_fit_pairs=15,original_check_pairs=15,coverage_gate=bool(coverage),
        rate_gate=bool(accurate),strata=strata,pooled={h:metrics(rows,y) for h,y in scores.items()},P1d=baseline['pooled_B'],
        reasons_all=dict(Counter(r['reason'] for r in loc if not r['valid'])),
        reasons_check=dict(Counter(loc[r['ep']]['reason'] for r in rows if not v[r['ep']])),
        local_signal=diagnostics(ps,rows,x,v),
        signal_units='For each region [endpoint,left,right], columns mean absolute RGB units (0..255), clipped depth-change mm (invalid set to zero). Separation compares two within-episode temporal changes across matched class members. Not structural truth. Pair ordering/strength is not a classifier.',
        freeze_for_fresh_pilot_only=bool(coverage and accurate),independent_blind_evidence=False,qualified_for_control=False,
        coupon_unobservable_proven=False,no_M7=True,holdout_access=False,new_simulation_episodes=0,online_attempts=0,
        cleanup=d.parent.process_check())
    assert report['cleanup']['ok']
    put(OUT/'decision.json',report)
    files=[*SRC,*[p for stage in STAGES.values() for p in stage if p!=OUT/'delivery_manifest.json']]
    put(OUT/'delivery_manifest.json',dict(status=status,parent=PIN,p1c=d.PIN,head=m['head'],slit_sha256=NET_PIN,
        files={KEY(p):sha(p) for p in files},no_M7=True,holdout_access=False))
    print(status,sha(OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    {'plan':plan,'extract':extract,'fit':fit,'predict':predict,'score':score}[sys.argv[1]]()
