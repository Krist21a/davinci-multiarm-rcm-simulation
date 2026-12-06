"""Spatially held-out depth checks on frozen row-zero reference-bank supports."""
from collections import Counter
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial import ConvexHull

import s2q3_entry_support_v1 as prior
import s2u3b1_planes as planes
from s2q3_refdiag_tap_v1 import observe


v=prior.v
q=prior.qual.parent.d
NAME='s2q3_entry_near_v1'
OUT=prior.OUT.with_name(NAME)
PROTO=prior.PROTO.with_name(NAME+'.json')
REG,START,LOCK,DEC,MAN=[OUT/n for n in ('registration.json','started.json','predictions.json','decision.json','delivery_manifest.json')]
PIN='570c4fd9da92a3df43e783a88dd124dc6016d41d7cb72afd866446cc022cb539'
SRC=list(dict.fromkeys([Path(__file__).resolve(),Path(planes.__file__),*prior.SRC]))


def design(u):
    return np.column_stack((u,np.ones(len(u))))


def geometry(u):
    rank=int(np.linalg.matrix_rank(design(u))) if len(u) else 0
    encloses=False
    if rank==3:
        hull=ConvexHull(u)
        encloses=bool(np.all(hull.equations[:,-1]<=1e-8))
    return dict(n=len(u),noncollinear=rank==3,encloses_center=encloses)


def annulus_fit(u,z):
    # The frozen estimator may refuse its final quality guard. Record the
    # pre-veto plane if it exists, but never return it to a reader or controller.
    out,l=observe(planes._station_depth,u,z)
    if 'value' not in l or 'res' not in l:
        return dict(stage='no_plane',n=len(z),beta=None)
    keep=l['keep'];A=design(u);coef,_,rank,_=np.linalg.lstsq(A[keep],1/z[keep],rcond=None)
    assert rank==3 and np.all(A@coef>0) and abs(1/coef[-1]-l['value'])<1e-12
    assert np.allclose(z-1/(A@coef),l['res'],rtol=0,atol=1e-12)
    return dict(stage='passed' if out is not None else 'terminal_veto',n=len(z),kept=int(keep.sum()),
        beta=coef.tolist(),sample_median_m=float(np.median(z)))


def make_prediction(xy,u,depth):
    assert xy.shape==u.shape==(len(depth),2) and len(np.unique(xy,axis=0))==len(xy)
    center=xy-u
    assert np.max(np.ptp(center,axis=0))<2e-4 and np.isfinite(u).all() and np.isfinite(depth).all() and (depth>0).all()
    dist=np.linalg.norm(u,axis=1);train=dist>4.;fit=annulus_fit(u[train],depth[train])
    targets=[]
    for isnear in (True,False):
        use=dist<=2. if isnear else (dist>2.)&(dist<=4.)
        b=dict(region='near' if isnear else 'ring',xy=xy[use].tolist(),dist_px=dist[use].tolist(),geometry=geometry(u[use]),pred_m=None)
        if fit['beta'] is not None:
            inv=design(u[use])@fit['beta']
            if np.all(inv>0):b['pred_m']=(1/inv).tolist()
        targets.append(b)
    return dict(center_hd=center.mean(axis=0).tolist(),nearest_px=float(min(dist)),train_xy=xy[train].tolist(),
        fit=fit,targets=targets)


def synthetic():
    u=np.array([(x,y) for x in range(-7,8) for y in range(-6,7)],float)+[.1,.2]
    xy=np.rint(u+[100,50]).astype(int);Z=1/(design(u)@[.002,-.003,7.7])
    first=make_prediction(xy,u,Z);z=Z.copy();z[np.linalg.norm(u,axis=1)<=4]+=.004
    assert make_prediction(xy,u,z)==first and first['fit']['stage']=='passed'
    for region in first['targets']:
        assert region['geometry']['encloses_center'] and np.max(abs(np.array(region['pred_m'])-
            np.array([Z[np.flatnonzero((xy==p).all(1))[0]] for p in region['xy']])))<1e-12
    far=u[:,0]>4
    no=make_prediction(xy[far],u[far],Z[far])
    assert no['targets'][0]['geometry']==dict(n=0,noncollinear=False,encloses_center=False)


def setup(mode):
    writes={'plan':[PROTO,REG],'predict':[START,LOCK],'score':[DEC,MAN]}[mode]
    need=[prior.MAN,prior.DEC,prior.qual.MAN,prior.qual.DEC,q.old.QM,v.q.PROTO,REG,PROTO,*writes]
    if mode=='score':need.extend((START,LOCK))
    caps=v.restrict(v.ROOT,v.EXT,need,writes,[OUT] if mode=='plan' else [])
    pm=v.read(v.CHECK(prior.MAN,PIN));base=v.read(v.CHECK(prior.DEC,pm['files'][v.KEY(prior.DEC)]))
    qm=v.read(v.CHECK(q.old.QM,v.qb.Q1));jobs=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    m=v.read(v.CHECK(prior.qual.MAN,prior.PIN));old=v.read(v.CHECK(prior.qual.DEC,m['files'][v.KEY(prior.qual.DEC)]))
    assert base['status']=='SUPPORT_ABLATION_COMPLETE' and old['status']=='PLANE_QUALITY_ATTRIBUTED' and len(old['rows'])==len(base['rows'])==22
    cohort=[]
    for i,(r,b) in enumerate(zip(old['rows'],base['rows'],strict=True)):
        e=r['ep'];assert (r['sha'],e,r['control'])==(b['sha'],b['ep'],bool(i%2)) and b['control']==r['control']
        j=jobs[e];assert j['split'] in ('train','calibration') and j['contrast_row']==9
        cohort.append(dict(ep=e,sha=r['sha'],bank=b['bank'],control=r['control'],pair=i//2,split=j['split'],band=j['guide_band_m']))
        if i%2:assert all(cohort[-1][k]==cohort[-2][k] for k in ('split','band','bank'))
    assert len({r['sha'] for r in cohort})==22
    for x in prior.SRC:v.CHECK(x,pm['files'][v.KEY(x)])
    spec=dict(parent=PIN,cohort=cohort,sources={v.KEY(x):v.sha(x) for x in SRC},
        population='Same 11 unique missing-entry-plane refusals and the same 11 homologous passed controls, same bank, split and order. Retrospective reference-only diagnosis on released serial 1, not a new validation set. No terminal, simulation, development group, holdout, second view, threshold change or online decisions.',
        split='Use actual frozen eroded predicted bank and original nonzero measured depth at pixel centers, BEFORE median, MAD or plane inlier selection. Divide by Euclidean distance to frozen subpixel station. Fit solely to r>4 native-image pixels, withholding ALL r<=4 pixels from every plane statistic, median, inlier selection, coefficient and comparator. Frozen image localization conditions on the original whole noisy image: this is a spatial holdout for the plane, NOT an end-to-end blind network test. A predicted bank is not a ground-truth material ID.',
        prediction='Run unchanged _station_depth on fit-only support; record stage and retain a computed pre-veto candidate for diagnostic prediction only, never accepting a refused READ. Compare inverse-depth plane and fit-only constant median. Save coordinates and predicted depths with write-once hash lock BEFORE reading archive native-depth values at evaluation pixels. Test actual distinct held positions, never compare an extrapolated center to a far pixel as if coincident.',
        coverage='Primary r<=2 pixels, secondary annulus 2<r<=4 only; never widen radius. Report pixel counts, nearest observed support, any single-pixel observations, noncollinear triplets, and whether the primary convex hull contains the center. Per-reference evaluable patch needs >=3 noncollinear held pixels with finite positive native AND measured depths and finite plane predictions; no imputation. No near patch or no fit -> no primary error. No hull enclosure -> cannot validate the subpixel station itself.',
        metrics='Separate for failures and passed controls, plus matched pairs. Signed predicted minus observed and absolute error mm at identical pixel centers; per patch median signed, median absolute, p95 absolute (numpy linear) and max; absolute error of fit-only constant median for comparison. Primary comparison is to pre-injection renderer depth (scorer only), secondary to noisy measured; native is not physical truth. Report patch-level distributions; no pooled independent pixel inference or clinical bound.',
        decision='Feasibility screen only: >=6/11 PAIRS must have evaluable primary patches on both sides. Otherwise NEAR_COVERAGE_LIMITED irrespective of any ring result. If coverage met, require every evaluable primary patch across both cohorts to have native p95 absolute error <=0.50 mm (descriptive engineering target, one injected-noise sigma, not a new READ gate) and median matched failed-bank plane error lower than its constant comparator to propose further near-support study. Otherwise with adequate coverage report NEAR_ERROR_NOT_SUPPORTED. Never freeze a revision, validate an unsupported center or reopen Q3 on these data.')
    if mode!='plan':assert v.read(v.CHECK(PROTO,v.read(REG)['protocol']))==spec
    return caps,qm,spec,old


def frame(caps,qm,r):
    root,receipt=v.input_receipt(caps,qm,dict(set='q1',ep=r['ep']))
    idx=root/'sensors.json';caps.add(idx);f=v.read(v.CHECK(idx,receipt['sensors']))[1]
    assert f['serial']==1 and f['role']=='review_ref' and f['file']=='sensor_001.npz' and f['sha256']==r['sha']
    path=root/f['file'];caps.add(path);return v.CHECK(path,r['sha']),f


def plan():
    _,_,s,_=setup('plan');synthetic()
    assert not OUT.exists() and not PROTO.exists() and v.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,s);v.put(REG,dict(protocol=v.sha(PROTO)));print('protocol',v.sha(PROTO))


def predict():
    caps,qm,s,old=setup('predict');assert v.q.p1.process_check()['ok']
    v.put(START,dict(protocol=v.sha(PROTO)));rows=[];err=None
    try:
        with q.channel(v.optical.PY,prior.W) as ask:
            for r,last in zip(s['cohort'],old['rows'],strict=True):
                path,f=frame(caps,qm,r)
                with np.load(path,allow_pickle=False) as z:
                    assert np.array_equal(z['K'],f['K']);rgb,meas=z['rgb'],z['depth']
                sl=np.s_[224:736,384:896];pkt=(rgb[sl],meas[sl]);w=ask(f['K'][2],[pkt,pkt])
                item=w['banks'][r['bank']];ref=last['result']['banks'][r['bank']]
                xy=np.array(item['xy']);u=np.array(item['u']);z=meas[xy[:,1],xy[:,0]].astype(float)
                assert w['uncut']==item['passed']==r['control'] and np.array_equal(z,item['depth'])
                assert abs(item['fit']*1000-ref['fitted_mm'])<1e-8 and len(z)==ref['n']
                rows.append(dict(r,prediction=make_prediction(xy,u,z)))
    except Exception:err=traceback.format_exc()
    cleanup=v.q.p1.process_check()
    v.put(LOCK,dict(protocol=v.sha(PROTO),start=v.sha(START),rows=rows,error=err,cleanup=cleanup,
        complete=not err and len(rows)==22 and cleanup['ok']))
    print('prediction lock',len(rows),v.sha(LOCK),err)


def errors(res):
    if len(res)==0:return None
    return dict(signed_median=float(np.median(res)),abs_median=float(np.median(abs(res))),
                abs_p95=float(np.percentile(abs(res),95,method='linear')),abs_max=float(abs(res).max()))


def score():
    caps,qm,s,_=setup('score');l=v.read(LOCK);assert l['protocol']==v.sha(PROTO) and l['start']==v.sha(START)
    rows=[];stats={};err=None;paired=[];status='NEAR_HARD_STOP'
    try:
        assert l['complete'] and not l['error'] and l['cleanup']['ok'],'incomplete predictions; scoring withheld'
        for row,r in zip(l['rows'],s['cohort'],strict=True):
            assert {k:row[k] for k in r}==r
            pr=row['prediction'];out=dict(r,nearest_px=pr['nearest_px'],fit_stage=pr['fit']['stage'])
            path,_=frame(caps,qm,r)
            with np.load(path,allow_pickle=False) as f:raw,meas=f['native_depth'],f['depth']
            for target in pr['targets']:
                xy=np.array(target['xy'],dtype=int).reshape(-1,2);x,y=xy.T;native=raw[y,x];observed=meas[y,x]
                keep=np.isfinite(native)&(native>0)&np.isfinite(observed)&(observed>0)
                g=geometry(xy[keep]-pr['center_hd'])
                pred=target['pred_m']
                o=dict(optical_n=len(xy),invalid_target_n=int((~keep).sum()),valid_geometry=g,
                    evaluable=pred is not None and g['noncollinear'],plane_native=None,plane_noisy=None,constant_native=None,samples=[])
                if pred is not None:
                    pred=np.array(pred);const=pr['fit']['sample_median_m']
                    a=1000*(pred[keep]-native[keep]);b=1000*(pred[keep]-observed[keep]);c=1000*(float(const)-native[keep].astype(float))
                    o.update(plane_native=errors(a),plane_noisy=errors(b),constant_native=errors(c))
                    o['samples']=[dict(x=int(x[t]),y=int(y[t]),native_m=float(native[t]),measured_m=float(observed[t]))
                        for t in np.flatnonzero(keep)]
                out[target['region']]=o
            rows.append(out)
        for region in ('near','ring'):
            for control in (False,True):
                pop=[r[region] for r in rows if r['control']==control];good=[z for z in pop if z['evaluable']]
                stats[region+('_control' if control else '_failed')]=dict(n=len(pop),any_valid=sum(z['valid_geometry']['n']>0 for z in pop),
                    valid_pixels=sum(z['valid_geometry']['n'] for z in pop),patches=len(good),enclosed=sum(z['valid_geometry']['encloses_center'] for z in good),
                    median_abs_median=None if not good else float(np.median([z['plane_native']['abs_median'] for z in good])),
                    worst_p95=None if not good else max(z['plane_native']['abs_p95'] for z in good))
        paired=[a['pair'] for a,b in zip(rows[::2],rows[1::2],strict=True) if a['near']['evaluable'] and b['near']['evaluable']]
        if len(paired)<6:status='NEAR_COVERAGE_LIMITED'
        else:
            delta=[rows[2*i]['near']['plane_native']['abs_median']-rows[2*i]['near']['constant_native']['abs_median'] for i in paired]
            ok=all(r['near']['plane_native']['abs_p95']<=.50 for r in rows if r['near']['evaluable']) and np.median(delta)<0
            status='NEAR_SUPPORT_STUDY_WARRANTED' if ok else 'NEAR_ERROR_NOT_SUPPORTED'
    except Exception:err=traceback.format_exc()
    cleanup=v.q.p1.process_check()
    if err or not cleanup['ok']:status='NEAR_HARD_STOP'
    v.put(DEC,dict(status=status,error=err,paired=paired,stats=stats,rows=rows,protocol=v.sha(PROTO),lock=v.sha(LOCK),
        cleanup=cleanup,split_counts=dict(Counter(r['split'] for r in rows)),revision_frozen=False,development_access=False,
        new_simulations=0,online_actions=0))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(x):v.sha(x) for x in [*SRC,PROTO,REG,START,LOCK,DEC]}))
    print(status,stats,'paired',paired,err,v.sha(MAN))


if __name__=='__main__':{'plan':plan,'predict':predict,'score':score}[sys.argv[1]]()
