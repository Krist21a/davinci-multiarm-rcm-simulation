"""Stopped passive geometry overlays on archived clean training exposures. No simulation steps."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np

import s2q2_fg_train_v1 as fg
import s2q2_slat_optomech_v1 as optics
import s2q2_slat_session_v1 as session
from s2q2_pipe_v1 import channel


v=fg.v
NAME='s2q2_passive_slat_v1'
OUT=fg.OUT.with_name(NAME)
STORE=v.EXT/NAME
PROTO=fg.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
BASE=OUT/'controls.json'
START=OUT/'render_started.json'
LAYERS=OUT/'render_receipt.json'
PRED=OUT/'branch_predictions.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PIN='48b301a396cdb12f1a4b2818843c479254e8d4ff3111a01ac1bfc14aed221f8d'
SRC=[Path(__file__).resolve(),Path(session.__file__),Path(optics.__file__),*fg.SRC]
OFFSETS=((0,0),(-3,0),(3,0),(0,-3),(0,3))
DEPTHS=(.124,.130)
TINTS=('grey','bank_like')
ANCHOR=(625,489)


def layerfile(i):return STORE/f'layer_{i:03d}.npz'


def setup(mode):
    basepin=fg.previous.PARENT
    modes={'plan':(PROTO,REG),'controls':(BASE,),'render':(START,LAYERS,*[layerfile(i) for i in range(160)]),
           'predict':(PRED,),'score':(DEC,MAN)}
    req=[PROTO,REG,fg.MAN,basepin,fg.parent.INDEX,v.q.PROTO,v.q.OUT/'delivery_manifest.json',*modes[mode]]
    if mode=='controls':req.append(fg.LOCK)
    if mode in ('render','predict','score'):req.extend([BASE,START,LAYERS])
    if mode in ('predict','score'):req.extend(layerfile(i) for i in range(160))
    if mode=='score':req.append(PRED)
    caps=v.restrict(v.ROOT,v.EXT,req,modes[mode],[OUT,STORE] if mode=='plan' else [])
    old=v.read(v.CHECK(fg.MAN,PIN));q2=v.read(v.CHECK(basepin,fg.previous.PIN))
    assert old['status']=='FG_TRAIN_INCONCLUSIVE_COVERAGE'
    for p in fg.SRC:v.CHECK(p,old['files'][v.KEY(p)])
    acq=v.read(v.CHECK(v.q.OUT/'delivery_manifest.json',v.qb.Q1))
    jobs=v.read(v.CHECK(v.q.PROTO,acq['files'][v.KEY(v.q.PROTO)]))['jobs']
    ix=v.read(v.CHECK(fg.parent.INDEX,q2['files'][v.KEY(fg.parent.INDEX)]))['train']
    rows=sorted((r for r in ix if r['set']=='q1' and r['row']==9 and r['band_id']==1 and r['class']=='clean'),key=lambda r:r['family'])
    assert len(rows)==len({r['family'] for r in rows})==32
    rows=rows[::4]
    for r in rows:
        j=jobs[r['ep']];assert (j['index'],j['split'],j['family'],j['contrast_row'],j['guide_band_m'])==(r['ep'],'train',r['family'],9,.0005)
    if mode!='plan':
        spec=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert spec['matrix']==matrix(rows) and spec['sources']=={v.KEY(p):v.sha(p) for p in SRC} and spec['parent']==PIN
    return caps,acq,rows,jobs,old


def matrix(rows):
    return [dict(slot=i*20+j*4+k*2+t,ep=r['ep'],family=r['family'],uv=[ANCHOR[0]+dx,ANCHOR[1]+dy],front=d,tint=tint)
            for i,r in enumerate(rows) for j,(dx,dy) in enumerate(OFFSETS) for k,d in enumerate(DEPTHS) for t,tint in enumerate(TINTS)]


def plan():
    _,_,rs,_,_=setup('plan')
    assert not any(p.exists() for p in (OUT,STORE,PROTO)) and v.q.p1.process_check()['ok']
    OUT.mkdir();STORE.mkdir()
    v.put(PROTO,dict(stage='Training-only paired CLEAN passive slat stress test; hybrid CoppeliaSim layer and frozen real simulation capture, not a new trajectory or a clinical result.',
        sources={v.KEY(p):v.sha(p) for p in SRC},parent=PIN,q1=v.qb.Q1,q2=fg.previous.PIN,matrix=matrix(rs),
        design='Use all 8 families at sorted ranks 0,4,...28 of 32 Q1 matched row9 band .0005 clean training families. Archive REVIEW serials 1 and 9 only (uncut reference, terminal current); no state restoration, robot, new closure or physics step. Confirm 9/9 prefix/farthest using independent uncut and terminal edges. Verify unmodified terminal RGB/noisy depth byte for byte by replaying original full sensor model with same noise seed.',
        geometry='Single stopped renderer, cuboid dimensions 0.68 x 1.08 x 0.12 mm, camera-facing. Native camera, same intrinsics as Q1. Front depth 124 or 130 mm. Fixed training fixture anchor HD (625,489), offsets in matrix. Grey emissive RGB [116,120,124] and a harder artificial tint equal to the median of valid left-bank RGB pixels of the clean baseline (locked before rendering). Ambient/diffuse/specular zero, no response/collision. Fixture world equals registered camera coordinates, never a network input. Z-buffer nearest of saved native scene and stopped slat; rerun full uncropped frozen make_stream_rgbd using same seed. Preserve sparse measured changes and slat-only native layer plus complete hashes; one attempt/no adaptive selection.',
        score='Freeze all sensor-only branch calls before attributing rays. Branch input identical to parent: noisy RGBD current + uncut reference, no native depth, IDs or mask. Primary effective negative requires paired baseline aperture pass, partial (not total) overlap with baseline aperture ROI, clean independent label, exact old veto, and every triggering HD pixel inside visible rendered slat AND analytic ray/cuboid first-hit within 0.05 mm of rendered depth and strictly in front of original native surface. Other same-veto rays mixed/unconfirmed, earlier refusals and no-veto remain in totals. Rows are not independent episodes.',
        decision='Any PARTIAL on a confirmed clean exposure is a counterexample. Require >=2 distinct mechanical families with effective synthetic negatives for interpreting the targeted test; report coverage by depth/tint and false PARTIAL on effective and all exposures. Zero false calls is only a bounded training stress result, never physical-occluder or Q3 qualification. Do not alter branch or threshold or evaluate Q2 calibration/Q3.',
        new_mechanical_episodes=0,new_closures=0,online_attempts=0,holdout_access=False,no_M7=True))
    v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def sha_a(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def packet(caps,acq,r):
    folder,rec=v.input_receipt(caps,acq,r);idx=folder/'sensors.json';caps.add(idx)
    fs=v.read(v.CHECK(idx,rec['sensors']));v.optical.d.review_pair(fs);un,f=fs[1],fs[9]
    assert un['role']=='review_ref' and f['role']=='review' and r['current']==f['sha256']
    assert np.array_equal(un['K'],f['K']) and all(np.allclose(un[k],f[k],rtol=0,atol=1e-7) for k in ('R','t'))
    assert np.allclose(f['K'],[1280,960,optics.F,optics.FAR],rtol=0,atol=1e-7)
    for fr in (un,f):caps.add(folder/fr['file'])
    ref=crop(*v.optical.d.algorithm.pixels(folder,un))
    with np.load(v.CHECK(folder/f['file'],f['sha256']),allow_pickle=False) as z:
        im,raw,depth,k=z['rgb'],z['native_depth'],z['depth'],z['K']
    assert np.array_equal(k,f['K']) and raw.shape==depth.shape==(960,1280) and raw.dtype==depth.dtype==np.float32
    assert np.isfinite(raw).all() and (raw>0).all()
    return ref,im,raw,depth,k,(un,f),folder,rec


def crop(im,z):return (im[224:736,384:896],z[224:736,384:896])


def truth(caps,folder,rec):
    p=folder/'packet_hashes.json';caps.add(p);refs=v.read(v.CHECK(p,rec['packets']))
    a=[]
    for i in (0,9):
        entry=refs[i];assert entry['scorer']==f'scorer/edges_{i:03d}.npz'
        p=folder/entry['scorer'];caps.add(p)
        with np.load(v.CHECK(p,entry['scorer_sha256']),allow_pickle=False) as z:a.append((z['edges'],sha_a(z['nodes'])))
    dm=v.DamageBaseline(a[0][0]).score(a[1][0])
    assert dm['prefix_rows']==dm['farthest_partial_row_end']==9 and not any(dm['faces'][8]) and v.within_envelope(dm,9)
    return dict(prefix=9,farthest=9,terminal_nodes=a[1][1],terminal_edges=sha_a(a[1][0]))


def controls():
    caps,m,rs,jobs,old=setup('controls');records=[]
    archived=v.read(v.CHECK(fg.LOCK,old['files'][v.KEY(fg.LOCK)]))['rows']
    oldrows={r['ep']:r for r in archived if r['src']=='Q1'}
    with channel(v.optical.PY,fg.previous.WORKER) as ask:
        for r in rs:
            ref,im,raw,depth,k,(u,f),folder,rec=packet(caps,m,r)
            j=jobs[r['ep']];seed=j['rgbd_seed_base']+9
            rebuilt,d,_=fg.previous.twin.make_stream_rgbd(im,raw,k,j['sigma_m'],seed)
            assert np.array_equal(rebuilt,im) and np.array_equal(d,depth)
            w=ask(k[2],[ref,crop(im,depth)])
            a=oldrows[r['ep']]
            assert a['sha']==f['sha256'] and a['ref']==u['sha256'] and a['reason']==w['reason']==None and a['call']=='UNKNOWN' and not w['veto']
            x,y=(np.array(w['banks'][0]['xy'])+[384,224]).T
            tint=np.rint(np.median(im[y,x][depth[y,x]>0],axis=0)).astype(int).tolist()
            region=(np.array(w['local'])+[384,224]).tolist()
            records.append(dict(ep=r['ep'],family=r['family'],current=f['sha256'],reference=u['sha256'],tint=tint,roi=region,
                input_hashes=[sha_a(im),sha_a(depth)],identity_replay=True,original_call=a['call'],**truth(caps,folder,rec)))
    v.put(BASE,dict(protocol=v.sha(PROTO),controls=records,worker_exited=True))


def render():
    caps,m,rs,jobs,_=setup('render')
    ctr=v.read(BASE);assert ctr['protocol']==v.sha(PROTO) and ctr['worker_exited']
    expected=matrix(rs);logs=[];requested=None;error=None;renderer=None
    ready=v.q.p1.process_check();assert ready['ok'] and [b['ep'] for b in ctr['controls']]==[r['ep'] for r in rs]
    v.put(START,dict(protocol=v.sha(PROTO),baseline=v.sha(BASE),pre=ready))
    try:
        with session.stopped() as (s,pid):
            renderer=dict(pid=pid,program_version=s.getInt32Param(s.intparam_program_version),sim_time=s.getSimulationTime())
            cam=optics.Camera(s)
            for i,(r,b) in enumerate(zip(rs,ctr['controls'],strict=True)):
                _,rgb,raw,orig,k,_,_,_=packet(caps,m,r);j=jobs[r['ep']]
                for job in expected[i*20:(i+1)*20]:
                    requested=job['slot'];color=[116,120,124] if job['tint']=='grey' else b['tint']
                    im,z,mask,c=cam.render(job['uv'],job['front'],color)
                    px,py=job['uv'];assert np.max(np.abs(im[py,px].astype(int)-color))<=2
                    yy,xx=np.nonzero(mask);draw=z[yy,xx]<raw[yy,xx]
                    native=raw.copy();image=rgb.copy()
                    y,x=yy[draw],xx[draw];native[y,x]=z[y,x];image[y,x]=im[y,x]
                    out,noisy,_=fg.previous.twin.make_stream_rgbd(image,native,k,j['sigma_m'],j['rgbd_seed_base']+9)
                    assert np.array_equal(image,out)
                    # Sparse lossless packet relative to the archived frame, including dropout halo.
                    cy,cx=np.nonzero(np.any(out!=rgb,axis=2)|(noisy!=orig))
                    p=layerfile(requested)
                    with p.open('xb') as stream:
                        np.savez_compressed(stream,xy=np.column_stack((xx,yy)),depth=z[yy,xx],color=im[yy,xx],visible=draw,
                            changed=np.column_stack((cx,cy)),rgb=out[cy,cx],noisy=noisy[cy,cx])
                    logs.append(dict(job=job,file=p.name,sha=v.sha(p),rgb=sha_a(out),depth=sha_a(noisy),center=c.tolist(),
                        visible=int(draw.sum()),changed=len(cy),pid=pid))
                    requested=None
                print('rendered',i+1,'/ 8 families',flush=True)
    except Exception as ex:
        error=repr(ex)
        raise
    finally:
        clean=v.q.p1.process_check()
        v.put(LAYERS,dict(protocol=v.sha(PROTO),started=v.sha(START),baseline=v.sha(BASE),rows=logs,total=160,
            renderer=renderer,interrupted_slot=requested,not_started=160-len(logs)-int(requested is not None),error=error,cleanup=clean))
        assert clean['ok']


def load_layers(rs):
    l=v.read(LAYERS);b=v.read(BASE);start=v.read(START)
    assert start['protocol']==b['protocol']==l['protocol']==v.sha(PROTO) and start['baseline']==l['baseline']==v.sha(BASE)
    assert l['started']==v.sha(START) and l['error'] is None and l['cleanup']['ok'] and l['not_started']==0 and l['interrupted_slot'] is None
    assert [r['job'] for r in l['rows']]==matrix(rs) and [r['ep'] for r in b['controls']]==[r['ep'] for r in rs]
    return l['rows'],b['controls']


def sparse(row):
    p=layerfile(row['job']['slot']);assert row['file']==p.name
    return np.load(v.CHECK(p,row['sha']),allow_pickle=False)


def predict():
    caps,m,rs,_,_=setup('predict');layers,base=load_layers(rs);out=[];clear=[]
    with channel(v.optical.PY,fg.WORKER) as ask:
        for i,(r,b) in enumerate(zip(rs,base,strict=True)):
            ref,im,_,z,k,_,_,_=packet(caps,m,r)
            assert [sha_a(im),sha_a(z)]==b['input_hashes']
            ans=ask(k[2],[ref,crop(im,z)]);assert ans['reason'] is None and ans['call']==b['original_call'] and not ans['xy']
            clear.append(dict(ep=r['ep'],**ans))
            for layer in layers[i*20:(i+1)*20]:
                im1,z1=im.copy(),z.copy()
                with sparse(layer) as a:
                    x,y=a['changed'].T;im1[y,x]=a['rgb'];z1[y,x]=a['noisy']
                assert sha_a(im1)==layer['rgb'] and sha_a(z1)==layer['depth']
                out.append(dict(slot=layer['job']['slot'],**ask(k[2],[ref,crop(im1,z1)])))
    v.put(PRED,dict(protocol=v.sha(PROTO),layers=v.sha(LAYERS),clear=clear,rows=out,worker_exited=True))


def score():
    caps,m,rs,_,_=setup('score');layers,base=load_layers(rs);pred=v.read(PRED)
    assert pred['layers']==v.sha(LAYERS) and pred['protocol']==v.sha(PROTO) and pred['worker_exited']
    assert [r['slot'] for r in pred['rows']]==list(range(160))
    assert [r['ep'] for r in pred['clear']]==[r['ep'] for r in rs] and all(r['call']=='UNKNOWN' and r['reason'] is None for r in pred['clear'])
    rows=[]
    for i,(r,b) in enumerate(zip(rs,base,strict=True)):
        _,_,raw,_,_,_,folder,rec=packet(caps,m,r);dm=truth(caps,folder,rec);assert all(b[k]==val for k,val in dm.items())
        roi=set(map(tuple,b['roi']))
        for layer in layers[i*20:(i+1)*20]:
            job=layer['job'];pr=pred['rows'][job['slot']]
            with sparse(layer) as a:
                cells={tuple(pt):float(z) for pt,z in zip(a['xy'],a['depth'],strict=True)}
                drawn={tuple(pt) for pt,yes in zip(a['xy'],a['visible'],strict=True) if yes}
                assert all((z<raw[y,x])==((x,y) in drawn) for (x,y),z in cells.items())
            partial_overlap=0<len(roi&drawn)<len(roi)
            hits=[]
            center=optics.center(job['uv'],job['front'])
            assert np.array_equal(center,layer['center']) and len(drawn)==layer['visible']
            for u,w in pr['xy']:
                xy=(u+384,w+224);x,y=xy
                zhit=optics.ray_depth(xy,center);rendered=cells.get(xy);background=float(raw[y,x])
                confirmed=(xy in drawn and rendered is not None and abs(zhit-rendered)<=.00005 and zhit<background)
                hits.append(dict(xy=xy,analytic=float(zhit) if np.isfinite(zhit) else None,rendered=rendered,original=background,slat=bool(confirmed)))
            assert (pr['reason']==fg.WHY)==bool(hits) and (pr['call']=='UNKNOWN' or pr['call']=='PARTIAL' and hits)
            effective=partial_overlap and bool(hits) and all(h['slat'] for h in hits)
            rows.append(dict(job,roi_overlap=len(roi&drawn),roi_size=len(roi),effective=effective,hits=hits,reason=pr['reason'],call=pr['call']))
    eff=[r for r in rows if r['effective']];families={r['family'] for r in eff};fp=[r for r in rows if r['call']=='PARTIAL']
    coverage=len(families)>=2
    status='SLAT_CLEAN_COUNTEREXAMPLE' if fp else 'SLAT_TRAIN_NO_FALSE_PARTIAL' if coverage else 'SLAT_INCONCLUSIVE_EFFECTIVE_CONTROLS'
    summary=[]
    for z in DEPTHS:
        for tint in TINTS:
            sub=[r for r in rows if r['front']==z and r['tint']==tint]
            summary.append(dict(front=z,tint=tint,n=len(sub),veto=sum(r['reason']==fg.WHY for r in sub),
                effective=sum(r['effective'] for r in sub),families=len({r['family'] for r in sub if r['effective']}),
                false_partial=sum(r['call']=='PARTIAL' for r in sub),false_effective=sum(r['call']=='PARTIAL' and r['effective'] for r in sub)))
    clean=v.q.p1.process_check();assert clean['ok']
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),predictions=v.sha(PRED),n=len(rows),effective=len(eff),
        effective_families=len(families),coverage=coverage,false_partial=len(fp),false_effective=sum(r['effective'] for r in fp),
        counts=dict(Counter(r['reason'] or 'aperture_pass' for r in rows)),summary=summary,rows=rows,cleanup=clean,
        new_closures=0,new_mechanical_episodes=0,online_attempts=0,calibration_access=False,evaluation_access=False,no_M7=True))
    files=[*SRC,PROTO,REG,BASE,START,LAYERS,PRED,DEC]
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in files},external={row['file']:row['sha'] for row in layers},store=str(STORE)))
    print(status,summary,v.sha(MAN),flush=True)


if __name__=='__main__':{'plan':plan,'controls':controls,'render':render,'predict':predict,'score':score}[sys.argv[1]]()
