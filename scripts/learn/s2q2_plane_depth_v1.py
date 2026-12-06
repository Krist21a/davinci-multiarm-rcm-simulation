"""Independent stopped planar metrology of native RGB vs object-ID metric depth."""
from pathlib import Path
import sys
import traceback

import numpy as np

import s2q2_plane_fixture_v1 as fixture
import s2q2_view_screen_v1 as prev


v=prev.v
owner=prev.owner
NAME='s2q2_plane_depth_v1'
OUT=prev.OUT.with_name(NAME)
PROTO=prev.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (prev.REG,prev.START,prev.DEC,prev.MAN)]
TAPE=OUT/'plane_samples.npz'
MODEL=OUT/'plane_fit.json'
PIN='aa4f02c982c303ff7cb5861aa8c415ccc7854065f4a85f809f0a6c82576653e1'
SRC=[Path(__file__).resolve(),Path(fixture.__file__),Path(owner.cam.__file__),Path(fixture.render.__file__),
     Path(prev.old.slat.session.__file__)]
TINT=[87,125,160]
ORIGIN=np.array([3.,3.,3.])
XY=np.array([(x,y) for y in (448,464,479,480,495,511) for x in (608,624,639,640,655,671)])
F=prev.old.dual.F
SLOPES=[(0,0)]+[p for g in (.5,1.,2.,3.) for p in ((g,0),(-g,0),(0,g),(0,-g))]+[(a,b) for a in (1,-1) for b in (1,-1)]
CASES=[(mm,a,b) for mm in (100,130,160) for a,b in SLOPES]
NAMES=('flat','signed','even','combined')
LIMIT=.000010


def setup(mode):
    stage={'plan':([PROTO,REG],[OUT]),'capture':([START,TAPE],[]),'fit':([MODEL],[]),'score':([DEC,MAN],[])}
    writes,dirs=stage[mode]
    req=[prev.MAN,prev.PROTO,prev.DEC,REG,PROTO,*writes]
    if mode=='capture':req.append(owner.SCENE)
    if mode in ('fit','score'):req.extend((START,TAPE))
    if mode=='score':req.extend((MODEL,prev.TAPE))
    v.restrict(v.ROOT,v.EXT,req,writes,dirs)
    m=v.read(v.CHECK(prev.MAN,PIN))
    hist=v.read(v.CHECK(prev.PROTO,m['files'][v.KEY(prev.PROTO)]))
    result=v.read(v.CHECK(prev.DEC,m['files'][v.KEY(prev.DEC)]))
    assert result['status']=='VIEW_SCREEN_NONE_AT_FIXED_OFFSETS' and result['evidence']['tape']==m['files'][v.KEY(prev.TAPE)]
    spec=dict(parent=PIN,source={v.KEY(p):v.sha(p) for p in SRC},scene=hist['scene'],screen_samples=result['evidence']['tape'],
        cases=[list(c) for c in CASES],pixels=XY.tolist(),origin=ORIGIN.tolist(),tint=TINT,normal_ID_normal=[0,2,0],
        scope='Static calibration only: load pristine stopped scene, clone unchanged native endoscope with previous 1280x960 sampling helper at fixed remote world origin, identity rotation, all renderable geometry kept. No dynamics, joint reposition, tissue trajectory, classifier, calibration/evaluation split, or control. Plane-only capture, locked plane-only fit, then one comparison to frozen training-side screen tape. No replacement of native depth by ID or adjusted depth and no re-scoring of views.',
        sample='For z0=100/130/160 mm use z=z0+aX+bY in camera coordinates. 21 orientations/depth: flat, +/-0.5/1/2/3 slope separately on X,Y, four signed unit-slope diagonals. Fixed 15mm half-width in X,Y. Compare identical interior rays in modes 0,2,0, full scene, metric depth. Verify actual vertices (<2um), planarity, pure constant RGB, correct object ID at every sample, identical repeated mode-0 bytes, sensor readback, unchanged base, time and cleanup. No exclusion, repetition or adaptive grid.',
        truth='Metres of axial camera Z. From read-back plane z=c+aX+bY and ray r=[(639.5-u)/f,(479.5-v)/f,1], center depth=c/(1-a*rx-b*ry). Inverse depth slopes per image pixel g=(a,b)/(c*f). Fit in inverse depth to distinguish signed image displacement from an even slope-dependent render difference; compare predictions in metric depth.',
        models='Fit only 130mm flat and signed cardinal slopes 0.5 and 1 (9 cases). For d=1/zRGB-1/zID fix intercept at fit-flat median. OLS equally weighted rays: flat=intercept, signed adds g dot shift, even subtracts k*max(abs(g)), combined uses both. No historical samples or held plane measurements in fit. Evaluate every other configuration (54) at all pixels. Require max absolute ID-center and all flat RGB-center <=10um. A model explains these planes if ALL independent prediction errors <=10um. Select flat if qualified, otherwise signed/even only if one passes, else combined if neither simple model passes. Ambiguous if both nonflat simple models qualify. An even explanation needs k>0. Do not assert a renderer implementation from a fitted response.',
        transfer='Only after model lock: all 83 previously reported bare bank samples across eight train-scene views (bank geometric first-hit + bare sheet ID, not selected on error). Estimate each bank plane inverse-depth gradient from its sealed analytic depths/XY only; require noncollinear support and <=1e-8 1/m affine fit residual. Predict raw RGB-mode depth from archived ID depth and the locked plane parameters. Report coverage, fit range and per-view max/median error; quantitatively consistent only if 83/83 and max <=10um, and note any gradient outside measured domain. This comparison is a diagnostic, never an optical input or a retroactive pass. Preserve the original 50um gate.')
    if mode!='plan':assert spec==v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
    return spec,hist,result


def plan():
    spec,*_=setup('plan')
    assert not PROTO.exists() and not OUT.exists() and prev.old.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def plane_depth(vertices):
    points=vertices-ORIGIN
    B=np.c_[np.ones(4),points[:,:2]];beta,_,rank,_=np.linalg.lstsq(B,points[:,2],rcond=None)
    assert rank==3 and np.max(abs(B@beta-points[:,2]))<2e-6
    c,a,b=beta
    rays=(np.array([639.5,479.5])-XY)/F
    z=c/(1-rays@beta[1:])
    assert np.isfinite(z).all() and np.max(abs(rays*z[:,None]))<.014
    return beta,z,np.array([a,b])/(F*c)


def capture():
    spec,*_=setup('capture');assert prev.old.q.p1.process_check()['ok']
    v.put(START,dict(protocol=v.sha(PROTO),parent=PIN))
    rows=[];error=''
    try:
        with prev.old.slat.session.stopped() as (s,_):
            s.loadScene(str(v.CHECK(owner.SCENE,spec['scene'])));base=s.getObject('/EndoscopeCamera')
            assert abs(s.getObjectFloatParam(base,s.visionfloatparam_near_clipping)-.002)<1e-7
            assert abs(s.getObjectFloatParam(base,s.visionfloatparam_far_clipping)-.300)<1e-6
            objects=set(s.getObjectsInTree(s.handle_scene,s.handle_all,0))
            for mm,a,b in CASES:
                corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.015
                vertices=ORIGIN+np.c_[corners,.001*mm+corners@[a,b]]
                with fixture.plane(s,vertices,TINT) as (obj,actual),owner.cam.probe(s,base,np.eye(3),ORIGIN,XY) as sample:
                    beta,truth,g=plane_depth(actual);rgb,z=sample(0);code,zi=sample(2);rgb2,z2=sample(0)
                    assert np.all(prev.ids(code)==obj) and abs(rgb.astype(int)-TINT).max()<=2
                    assert np.array_equal(rgb,rgb2) and np.array_equal(z,z2)
                    assert np.isfinite(z).all() and np.isfinite(zi).all() and np.all((z>.002)&(z<.3)&(zi>.002)&(zi<.3))
                    rows.append(dict(actual=actual,beta=beta,truth=truth,g=g,z=z,zi=zi,code=code,rgb=rgb,obj=obj))
            assert objects==set(s.getObjectsInTree(s.handle_scene,s.handle_all,0)) and s.getSimulationTime()==0
    except Exception:error=traceback.format_exc()
    clean=prev.old.q.p1.process_check()
    with TAPE.open('xb') as f:
        np.savez_compressed(f,error=np.array(error),cleanup_ok=np.array(clean['ok']),count=np.array(len(rows)),
            protocol=np.array(v.sha(PROTO)),**({k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}))
    print('plane capture',len(rows),error,'cleanup',clean['ok'])


def features(g):
    return np.c_[g,-np.max(abs(g),axis=1)]


def fit():
    setup('fit');assert v.read(START)['protocol']==v.sha(PROTO)
    with np.load(TAPE,allow_pickle=False) as z:
        assert str(z['protocol'])==v.sha(PROTO)
        ok=int(z['count'])==len(CASES) and bool(z['cleanup_ok']) and not str(z['error'])
        out=dict(capture=v.sha(TAPE),protocol=v.sha(PROTO),complete=ok,coeff={})
        if ok:
            train=np.array([m==130 and a*b==0 and max(abs(a),abs(b))<=1 for m,a,b in CASES]);assert train.sum()==9
            delta=1/z['z'][train].astype(float)-1/z['zi'][train].astype(float)
            intercept=float(np.median(delta[0]));assert [c for c,keep in zip(CASES,train,strict=True) if keep][0]==(130,0,0)
            X=np.repeat(features(z['g'][train]),len(XY),axis=0);y=delta.ravel()-intercept
            for name,ix in zip(NAMES,[[],[0,1],[2],[0,1,2]],strict=True):
                w=np.zeros(3)
                if ix:
                    w[ix],_,rank,_=np.linalg.lstsq(X[:,ix],y,rcond=None);assert rank==len(ix)
                out['coeff'][name]=[intercept,*w.tolist()]
        else:out['error']=str(z['error'])
    v.put(MODEL,out)


def predict(zi,g,coeff):
    bias,*weights=coeff
    return 1/(1/zi+bias+(features(g)@weights)[:,None])


def summarize(err):
    x=np.asarray(err)*1e6
    return dict(median_signed_um=float(np.median(x)),p95_abs_um=float(np.percentile(abs(x),95)),max_abs_um=float(abs(x).max()))


def transfer(spec,prior,screen,coeff,domain):
    sheet=screen['evidence']['sheet'];rows=[];pooled=[];within=0
    with np.load(v.CHECK(prev.TAPE,spec['screen_samples']),allow_pickle=False) as z:
        for key in prior['order']:
            xy=z[key+'_xy'];zi=z[key+'_bid_z'].astype(float);native=z[key+'_bare'].astype(float)
            residual=[]
            for bank in ('left','right'):
                depths=z[key+'_'+bank];p=np.isfinite(depths)&z[key+'_'+bank+'_first'];mask=p&(z[key+'_bid']==sheet)
                if not mask.any():continue
                coords=xy[p].astype(float);A=np.c_[coords-coords.mean(0),np.ones(len(coords))]
                w,_,rank,_=np.linalg.lstsq(A,1/depths[p],rcond=None)
                if rank!=3 or np.max(abs(A@w-1/depths[p]))>1e-8:continue
                gg=w[:2][None,:];est=predict(zi[mask][None,:],gg,coeff)[0]
                within+=int(mask.sum())*int(np.max(abs(gg))<=domain+1e-8)
                residual.extend((native[mask]-est).tolist())
            pooled.extend(residual)
            rows.append(dict(view=key,n=len(residual),error=summarize(residual) if residual else None))
    return dict(rows=rows,n=len(pooled),in_gradient_magnitude_range=within,pooled=summarize(pooled) if pooled else None,
        within_10um=int(np.sum(np.abs(pooled)<=LIMIT)),consistent=len(pooled)==83 and bool(np.max(np.abs(pooled))<=LIMIT))


def score():
    spec,hist,parent=setup('score');model=v.read(MODEL)
    assert model['capture']==v.sha(TAPE) and model['protocol']==v.sha(PROTO)
    report={};status='PLANE_CAPTURE_HARD_STOP'
    if model['complete']:
        with np.load(TAPE,allow_pickle=False) as z:
            native,zi,truth,g=(z[k].astype(float) for k in ('z','zi','truth','g'))
        test=np.array([not (m==130 and a*b==0 and max(abs(a),abs(b))<=1) for m,a,b in CASES])
        flat=np.array([a==b==0 for _,a,b in CASES]);assert test.sum()==54
        geometry_ok=abs(zi-truth).max()<=LIMIT and abs(native[flat]-truth[flat]).max()<=LIMIT
        report.update(id_center=summarize(zi-truth),native_flat=summarize(native[flat]-truth[flat]),
            holdout_configurations=int(test.sum()),checked_pixels=int(test.sum())*len(XY),models={},cases=[])
        for i,(mm,a,b) in enumerate(CASES):
            report['cases'].append(dict(depth_mm=mm,a=a,b=b,fit=not bool(test[i]),median_normal_minus_id_um=float(np.median(native[i]-zi[i])*1e6),
                normal_center=summarize(native[i]-truth[i]),id_center=summarize(zi[i]-truth[i])))
        passed={}
        for name,coeff in model['coeff'].items():
            err=native[test]-predict(zi[test],g[test],coeff)
            passed[name]=bool(geometry_ok and abs(err).max()<=LIMIT and (name!='even' or coeff[3]>0))
            report['models'][name]=dict(coeff=coeff,error=summarize(err),within_10um=int((abs(err)<=LIMIT).sum()),pass_all=passed[name])
        choice=('flat' if passed['flat'] else 'ambiguous' if passed['signed'] and passed['even'] else 'signed' if passed['signed']
                else 'even' if passed['even'] else 'combined' if passed['combined'] else None)
        report['selected']=choice
        if not geometry_ok:status='PLANE_CENTER_CONTROL_FAILED'
        elif choice in NAMES:
            report['comparison']=transfer(spec,hist,parent,model['coeff'][choice],float(np.max(abs(g))))
            status='PLANE_RESPONSE_TRANSFERS' if report['comparison']['consistent'] else 'PLANE_RESPONSE_NOT_CONFIRMED_ON_BANKS'
        else:status='PLANE_RESPONSE_UNRESOLVED'
    clean=prev.old.q.p1.process_check();assert clean['ok']
    v.put(DEC,dict(status=status,report=report,protocol=v.sha(PROTO),start=v.sha(START),model=v.sha(MODEL),
        sample_sha=v.sha(TAPE),error=model.get('error'),cleanup=clean,closures=0,episodes=0,changed_prior_decision=False))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,TAPE,MODEL,DEC]}))
    print(status,report.get('models'),report.get('comparison'),v.sha(MAN))


if __name__=='__main__':{'plan':plan,'capture':capture,'fit':fit,'score':score}[sys.argv[1]]()
