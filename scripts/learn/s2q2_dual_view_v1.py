"""Paired passive observability on six frozen training states, not an online reader."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

import s2q2_dual_render_v1 as render
import s2q2_slat_trial_v1 as slat
from s2q2_pipe_v1 import channel


v=slat.v
fg=slat.fg
twin=fg.previous.twin
NAME='s2q2_dual_view_v1'
OUT=slat.OUT.with_name(NAME)
STORE=v.EXT/NAME
PROTO=slat.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
START=OUT/'render_started.json'
CAP=OUT/'capture.json'
PRED=OUT/'sensor_lock.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PIN='1110ed8cd76bd8e5e8ba9fd89f215c15d5f6d26d963736f484b46ca26445446c'
WORKER=v.HERE/'s2q2_dual_optics_v1.py'
SRC=[Path(__file__).resolve(),Path(render.__file__),WORKER,*slat.SRC]
EPISODES=(345,349,517,513,729,733)
SLOTS={349:23,513:43,733:103}
CROP=np.array([384,224])
F=slat.optics.F


def output(i):return STORE/f'ep{i:03d}.npz'


def prepare(stage):
    writes={'plan':[PROTO,REG],'capture':[START,CAP,*map(output,EPISODES)],'predict':[PRED],'score':[DEC,MAN]}[stage]
    inherited=[slat.MAN,slat.DEC,slat.BASE,slat.LAYERS,fg.MAN,fg.DEC,fg.previous.PARENT,fg.parent.INDEX,
               v.q.PROTO,v.q.OUT/'delivery_manifest.json']
    req=[*inherited,PROTO,REG,*writes]
    if stage!='plan':req.extend([START,CAP,*map(output,EPISODES)])
    if stage=='capture':req.extend([slat.layerfile(i) for i in SLOTS.values()])
    if stage=='score':req.append(PRED)
    caps=v.restrict(v.ROOT,v.EXT,req,writes,[OUT,STORE] if stage=='plan' else [])
    sm=v.read(v.CHECK(slat.MAN,PIN));fm=v.read(v.CHECK(fg.MAN,slat.PIN));assert sm['parent']==slat.PIN
    for p in slat.SRC:v.CHECK(p,sm['files'][v.KEY(p)])
    d=v.read(v.CHECK(slat.DEC,sm['files'][v.KEY(slat.DEC)]));fd=v.read(v.CHECK(fg.DEC,fm['files'][v.KEY(fg.DEC)]))
    pos={r['family']:r for r in fd['evidence'] if r['src']=='Q1' and r['group']=='residual' and r['call']=='PARTIAL'}
    neg={r['family']:r for r in d['rows'] if r['effective'] and r['uv']==list(slat.ANCHOR) and r['call']=='PARTIAL'
         and r['tint']=='bank_like' and r['front']==.130}
    groups=sorted(pos.keys()&neg.keys())
    assert groups==[13,22,61] and tuple(i for g in groups for i in (pos[g]['ep'],neg[g]['ep']))==EPISODES
    assert SLOTS=={neg[g]['ep']:neg[g]['slot'] for g in groups}
    q2=v.read(v.CHECK(fg.previous.PARENT,fg.previous.PIN));ix=v.read(v.CHECK(fg.parent.INDEX,q2['files'][v.KEY(fg.parent.INDEX)]))['train']
    rows={r['ep']:r for r in ix if r['set']=='q1' and r['ep'] in EPISODES}
    acq=v.read(v.CHECK(v.q.OUT/'delivery_manifest.json',v.qb.Q1));jobs=v.read(v.CHECK(v.q.PROTO,acq['files'][v.KEY(v.q.PROTO)]))['jobs']
    assert all(rows[i]['family']==jobs[i]['family'] and jobs[i]['split']=='train' and rows[i]['row']==9 and rows[i]['band_id']==1 for i in EPISODES)
    if stage!='plan':
        spec=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert spec['sources']=={v.KEY(p):v.sha(p) for p in SRC} and spec['parent']==PIN
    return caps,sm,acq,jobs,rows,pos,neg


def plan():
    prepare('plan');assert not any(p.exists() for p in (OUT,STORE,PROTO)) and v.q.p1.process_check()['ok']
    OUT.mkdir();STORE.mkdir()
    v.put(PROTO,dict(parent=PIN,sources={v.KEY(p):v.sha(p) for p in SRC},episodes=list(EPISODES),slots=SLOTS,
        cohort='Intersection of all training families with true isolated row9 residual and a clean positive at the same original central 130mm bank-like slat placement. All 3 matched families, no substitution. Conditioned on previous errors; neither generalization nor prevalence. Keep original REVIEW sensor pixels as first view, including exact frozen negative overlays. At both view poses verify frozen 24x14 live-triangle mesh from terminal scorer tables; NEVER give geometry to optics.',
        view='Single fixed alternative pose: calibrated native WORK camera already observed in this episode (~5.4 degrees from REVIEW). Contrary to a static pair the original serial8 has different nodes. Freeze serial9 geometry and (if present) original cuboid in world space. Use stored WORK native image as scene context and separately render serial8/serial9 sheet at WORK. Remove old visible sheet and rerender terminal mesh/texture; never warp REVIEW to fake newly visible background. Where background was hidden by old sheet, new depths farther than old +1.5mm are unresolved. Unresolved pixels black/zero, never issue a positive based on their neighborhood. Slat can replace unknown only if demonstrably in front of old visible depth. Non-sheet scene context is measured at WORK; not a complete reconstruction of all robot joints. No motion, no closure, no dynamics.',
        identity='Use original intrinsics, original registered uncut REVIEW/WORK references, original same-operation RGB-D corruption and exposure seeds. Assert byte-exact baseline retexturing and corruption at both actual native views, historical first-view noisy input hashes on overlays and reproduction of all first-view trigger pixels. Verify stopped camera/mesh readback. In a radius-12px native disk about projected original fixture center at each original pose require >=90% agreement of near-surface masks and >=8 overlapping valid surface pixels, with native p95 depth disagreement <=1.5mm. Original ROI 0.10<z<0.16m is an acquisition check, not a classifier. If fidelity/unknown coverage fails report acquisition inconclusive, not biological or optical failure.',
        optical='Only uncut/current sensor crops per view in audited subprocess with frozen slit. Local ROI from visible tips/adjacent predicted banks, with original geometry and tool checks. For WORK find gap-to-bank adjacent 4-neighbor pairs with positive measured depths differing <=1.5mm and RGB max-channel difference <=24/255. A visible edge segment needs >=3 distinct 8-connected gap pixels paired with >=3 distinct 8-connected bank pixels of the same side (each consecutive pair moves by <=1 on each side). No native-depth filling, hidden masks/absolute coordinates, metadata-based classes, or threshold sweeps.',
        pairing='Anchor using first-view measured veto pixels ONLY, not row/geometry. Require second-view segment within 1.5px of an anchor projected using measured depth and camera calibration, <=1.5mm depth difference, and reciprocal reprojection <=1.5px. Require original and alternative first-shot evidence; either view unavailable -> UNKNOWN. This is a visible-contact candidate not proof of a structural bond. Separately invalidate positive candidates if capture holes lie within 2px of any supporting WORK pixel. Report local holes even on abstentions.',
        decision='Known frozen group pairing only. Any mimicking clean segment falsifies this discriminator. With all six fidelity/attribution checks passing and zero mimics require >=2/3 true states with a tracked segment to justify fresh development only. If no segment or insufficient support, report inconclusive/no route at this pose and recommend P2 mechanics review; fidelity failure alone is not a reason to abandon RGB-D. No claim of qualification, H1/H2, closure or withdrawal.',new_closures=0,online_attempts=0,no_M7=True))
    v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def xyz(uv,z,k):
    return np.r_[(k[:2]*.5-np.asarray(uv)-.5)/k[2],1.]*z


def project(p,k):
    return k[:2]*.5-.5-k[2]*p[:2]/p[2]


def reproject(uv,z,a,b,k):
    R,t=a;Q,u=b;p=(xyz(uv,z,k)@R.T+t-u)@Q
    return project(p,k),float(p[2])


def geometry(caps,folder,rec,i):
    p=folder/'packet_hashes.json';caps.add(p);entry=v.read(v.CHECK(p,rec['packets']))[i]
    assert entry['scorer']==f'scorer/edges_{i:03d}.npz'
    p=folder/entry['scorer'];caps.add(p)
    with np.load(v.CHECK(p,entry['scorer_sha256']),allow_pickle=False) as a:
        return a['nodes'],a['edges']


def faces(edges):
    alive={tuple(sorted((a,b))):c for a,b,c in edges}
    return [ix for ix,keys in twin._SURFACE_TRIS if all(alive.get(e,0) for e in keys)]


def fidelity(raw,z,uv):
    x,y=np.rint(uv).astype(int);dy,dx=np.ogrid[-12:13,-12:13];disk=dx*dx+dy*dy<=144
    a,b=(v[y-12:y+13,x-12:x+13][disk] for v in (raw,z))
    near=lambda t:(t>.10)&(t<.16)
    both=near(a)&near(b);agree=float((near(a)==near(b)).mean());n=int(both.sum())
    err=float(1000*np.percentile(np.abs(a[both]-b[both]),95)) if n else None
    return dict(n=n,near_mask_agreement=agree,p95_mm=err,ok=bool(agree>=.90 and n>=8 and err<=1.5))


def capture():
    caps,sm,acq,js,rs,_,_=prepare('capture')
    layers=v.read(v.CHECK(slat.LAYERS,sm['files'][v.KEY(slat.LAYERS)]))['rows']
    controls=v.read(v.CHECK(slat.BASE,sm['files'][v.KEY(slat.BASE)]))['controls']
    assert v.q.p1.process_check()['ok'];v.put(START,dict(protocol=v.sha(PROTO),episodes=list(EPISODES)))
    results=[];error=None;current=None
    try:
        with slat.session.stopped() as (s,_):
            cam=render.camera(s);tick=s.getSimulationTime()
            for i in EPISODES:
                current=i;r=rs[i];j=js[i];folder,rec=v.input_receipt(caps,acq,r)
                idx=folder/'sensors.json';caps.add(idx);fs=v.read(v.CHECK(idx,rec['sensors']))
                v.optical.d.review_pair(fs);assert fs[9]['sha256']==r['current']
                R,t=np.asarray(fs[9]['R']),np.asarray(fs[9]['t'])
                Q,u=np.asarray(fs[8]['R']),np.asarray(fs[8]['t']);k=np.asarray(fs[9]['K'])
                assert np.allclose(k,[1280,960,F,.3],atol=1e-7,rtol=0) and np.array_equal(k,fs[8]['K'])
                for n in (0,1):
                    assert np.allclose(fs[n]['R'],fs[n+8]['R'],rtol=0,atol=1e-7) and np.allclose(fs[n]['t'],fs[n+8]['t'],rtol=0,atol=1e-7)
                load={}
                for n in (8,9):
                    p=folder/fs[n]['file'];caps.add(p)
                    with np.load(v.CHECK(p,fs[n]['sha256']),allow_pickle=False) as a:load[n]=(a['rgb'],a['native_depth'],a['depth'])
                N0,E0=geometry(caps,folder,rec,8);N,E=geometry(caps,folder,rec,9)
                assert np.array_equal(E,E0)
                B=v.DamageBaseline(geometry(caps,folder,rec,0)[1]);dm=B.score(E);is_slat=i in SLOTS
                assert (dm['prefix_rows'],dm['farthest_partial_row_end'])==(9 if is_slat else 8,9)
                surf=faces(E);main=render.mesh(s,N,surf);other=render.mesh(s,N0,surf)
                orig=render.depth(s,cam,main,R,t);at8=render.depth(s,cam,other,Q,u);new=render.depth(s,cam,main,Q,u)
                assert s.getSimulationTime()==tick
                for n,nodes,A,o in ((8,N0,Q,u),(9,N,R,t)):
                    im,raw,noisy=load[n]
                    again=twin.render_unprinted_twin(im,raw,k,(nodes.reshape(-1,3)-o)@A,E,j['appearance_seed'])
                    _,d,_=twin.make_stream_rgbd(again,raw,k,j['sigma_m'],j['rgbd_seed_base']+n)
                    assert np.array_equal(again,im) and np.array_equal(d,noisy)
                uv2,_=reproject(slat.ANCHOR,.130,(R,t),(Q,u),k)
                same=[fidelity(load[9][1],orig,slat.ANCHOR),fidelity(load[8][1],at8,uv2)]
                im8,z8,_=load[8];im9,_,d9=load[9]
                im,z,unknown,_,_=render.composite(z8,im8,at8,new)
                # Reapply the original photometric model once to the new stationary surface.
                rgb=twin.render_unprinted_twin(im,z,k,(N.reshape(-1,3)-u)@Q,E,j['appearance_seed'])
                rgb[unknown]=0
                slat_z=None;slat_visible=None
                target_depth=None
                if is_slat:
                    L=layers[SLOTS[i]];b=next(b for b in controls if b['ep']==i)
                    assert L['job']['ep']==i and L['job']['uv']==list(slat.ANCHOR) and L['job']['front']==.130
                    with slat.sparse(L) as a:
                        x,y=a['changed'].T;im9=im9.copy();d9=d9.copy();im9[y,x]=a['rgb'];d9[y,x]=a['noisy']
                    assert slat.sha_a(im9)==L['rgb'] and slat.sha_a(d9)==L['depth']
                    h=s.createPrimitiveShape(s.primitiveshape_cuboid,slat.optics.SIZE.tolist(),0)
                    M=np.column_stack((R,R@np.array(L['center'])+t))
                    s.setObjectMatrix(h,-1,M.ravel().tolist())
                    assert np.allclose(np.array(s.getObjectMatrix(h,-1)).reshape(3,4),M,atol=2e-7,rtol=0)
                    slat_z=render.depth(s,cam,h,Q,u)
                    slat_visible=slat_z<np.where(unknown,z8,z)
                    # The saved cuboid is unlit and uniform.
                    rgb[slat_visible]=b['tint'];z[slat_visible]=slat_z[slat_visible];unknown[slat_visible]=False
                else:
                    central=[ix for ix in surf if ix[0]==8*24+11 and
                             set(ix)<=set([8*24+11,8*24+12,9*24+11,9*24+12])]
                    assert len(central)==1
                    h=render.mesh(s,N,central);target_depth=render.depth(s,cam,h,Q,u)
                im2,d2,_=twin.make_stream_rgbd(rgb,z,k,j['sigma_m'],j['rgbd_seed_base']+8)
                assert (d2[unknown]==0).all() and s.getSimulationTime()==tick
                target=slat_visible if is_slat else np.isfinite(target_depth)&~unknown&(np.abs(z-target_depth)<=.00005)
                file=output(i)
                with file.open('xb') as w:
                    np.savez_compressed(w,im1=slat.crop(im9,d9)[0],z1=slat.crop(im9,d9)[1],
                        im2=slat.crop(im2,d2)[0],z2=slat.crop(im2,d2)[1],missing=unknown[224:736,384:896],
                        target=target[224:736,384:896])
                results.append(dict(ep=i,sha=v.sha(file),pose1=fs[9],pose2=fs[8],reproduction=same,
                    frozen_nodes=slat.sha_a(N),frozen_edges=slat.sha_a(E),original_nodes8=slat.sha_a(N0),
                    old_motion_mm=float(1000*np.linalg.norm((N-N0).reshape(-1,3),axis=1).max()),
                    controls_byte_identical=True,time=tick))
                current=None
    except Exception as e:
        error=repr(e);raise
    finally:
        cleanup=v.q.p1.process_check()
        v.put(CAP,dict(protocol=v.sha(PROTO),start=v.sha(START),rows=results,error=error,interrupted=current,cleanup=cleanup))
        assert cleanup['ok']


def segments(w):
    # Keep pairs together: both gap and bank endpoints must follow the same local contact.
    pairs=np.array(w['contacts'])
    groups=[]
    if not len(pairs):return groups
    for side in (2,3):
        ps=pairs[pairs[:,4]==side];left=set(range(len(ps)))
        while left:
            seed=left.pop();queue=[seed];idx=[seed]
            while queue:
                a=ps[queue.pop()]
                take=[n for n in left if max(abs(ps[n,:4]-a[:4]))<=1]
                left.difference_update(take);queue.extend(take);idx.extend(take)
            comp=ps[idx]
            if min(len(set(map(tuple,comp[:,p:p+2]))) for p in (0,2))>=3:groups.append(comp)
    return groups


def match(a,b,pa,pb,k):
    result=[]
    if not a['usable'] or not b['usable']:return result
    for group in segments(b):
        for x,y,z in a['veto']:
            here=np.array([x,y])+CROP;there,zb=reproject(here,z,pa,pb,k)
            for bx,by,_,_,_,bd in group:
                other=np.array([bx,by])+CROP;back,za=reproject(other,bd,pb,pa,k)
                if max(np.linalg.norm(other-there),np.linalg.norm(here-back))<=1.5 and max(abs(bd-zb),abs(z-za))<=.0015:
                    result.append(dict(anchor=[x,y],matched=[int(bx),int(by)],segment=group[:,:5].astype(int).tolist()))
                    break
    return result


def captures():
    c=v.read(CAP)
    assert c['start']==v.sha(START) and c['protocol']==v.sha(PROTO) and c['cleanup']['ok'] and c['error'] is None
    assert [r['ep'] for r in c['rows']]==list(EPISODES)
    return c['rows']


def predict():
    caps,_,acq,_,rs,_,_=prepare('predict');out=[]
    with channel(v.optical.PY,WORKER) as ask:
        for cap in captures():
            i=cap['ep'];folder,rec=v.input_receipt(caps,acq,rs[i]);idx=folder/'sensors.json';caps.add(idx)
            fs=v.read(v.CHECK(idx,rec['sensors']));k=np.array(fs[9]['K'])
            views=[]
            with np.load(v.CHECK(output(i),cap['sha']),allow_pickle=False) as packet:
                for n,suffix in ((1,'1'),(0,'2')):
                    f=fs[n];caps.add(folder/f['file']);ref=slat.crop(*v.optical.d.algorithm.pixels(folder,f))
                    views.append(ask(k[2],[ref,(packet['im'+suffix],packet['z'+suffix])]))
            poses=[(np.array(fs[n]['R']),np.array(fs[n]['t'])) for n in (9,8)]
            tracks=match(*views,*poses,k)
            out.append(dict(ep=i,views=views,tracks=tracks,second_segments=len(segments(views[1]))))
    v.put(PRED,dict(protocol=v.sha(PROTO),capture=v.sha(CAP),rows=out,worker_exited=True))


def score():
    _,_,_,_,rs,pos,neg=prepare('score');pred=v.read(PRED);caps=captures()
    assert pred['capture']==v.sha(CAP) and pred['protocol']==v.sha(PROTO) and pred['worker_exited']
    out=[]
    for cap,p in zip(caps,pred['rows'],strict=True):
        i=cap['ep'];g=rs[i]['family'];assert p['ep']==i
        a,b=p['views'];sl=i in SLOTS
        exp=[(np.array(h['xy'])-CROP).tolist() for h in neg[g]['hits']] if sl else pos[g]['xy']
        assert [v[:2] for v in a['veto']]==exp and a['reason']==fg.WHY
        with np.load(v.CHECK(output(i),cap['sha']),allow_pickle=False) as pkt:
            missing=pkt['missing'];halo=ndimage.maximum_filter(missing,size=5)
            inside=[]
            for track in p['tracks']:
                xy=np.array(track['segment'])[:,:4].reshape(-1,2)
                if not halo[xy[:,1],xy[:,0]].any():inside.append(track)
            center=np.rint(b['tip']).astype(int)
            yy,xx=np.ogrid[:512,:512];roi=(xx-center[0])**2+(yy-center[1])**2<=12**2
            # Without a candidate, unknown pixels in its search region censor a negative result.
            k=np.array(cap['pose1']['K']);poses=[(np.array(cap[key]['R']),np.array(cap[key]['t'])) for key in ('pose1','pose2')]
            proj=[reproject(np.array([x,y])+CROP,z,*poses,k)[0]-CROP for x,y,z in a['veto']]
            region=roi.copy()
            for x,y in proj:region|=(xx-x)**2+(yy-y)**2<=12**2
            holes=int(missing[region].sum())
            target_match=any(pkt['target'][tr['matched'][1],tr['matched'][0]] for tr in inside)
            target_n=int(np.count_nonzero(pkt['target']))
            target_valid=int(np.count_nonzero(pkt['target']&(pkt['z2']>0)))
        rep=all(r['ok'] for r in cap['reproduction'])
        interpretable=bool(rep and (inside or holes==0))
        out.append(dict(ep=i,family=g,kind='slat' if sl else 'residual',first_witness=len(exp),second_reason=b['reason'],
            second_veto=len(b['veto']),second_valid_gap=b['valid_gap'],second_contacts=len(b['contacts']),
            second_segments=p['second_segments'],tracks=len(p['tracks']),uncontaminated_tracks=len(inside),holes=holes,
            fid=rep,interpretable=interpretable,second_match_on_target=bool(target_match),
            second_projected_target_px=target_n,second_valid_target_depth=target_valid,
            candidate='CONTACT_CANDIDATE' if rep and inside else 'UNKNOWN'))
    fp=sum(r['candidate']=='CONTACT_CANDIDATE' and r['kind']=='slat' for r in out)
    tp=sum(r['candidate']=='CONTACT_CANDIDATE' and r['kind']=='residual' and r['second_match_on_target'] for r in out)
    complete=all(r['interpretable'] for r in out)
    status=('DUAL_CLEAN_MIMIC' if fp else 'DUAL_INCONCLUSIVE_RECONSTRUCTION' if not complete else
            'DUAL_TRAIN_CONTACT_ONLY' if tp>=2 else 'DUAL_NO_SUPPORTED_CONTACT_AT_THIS_POSE')
    clean=v.q.p1.process_check();assert clean['ok']
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),sensor_lock=v.sha(PRED),rows=out,true_candidates=tp,
        false_candidates=fp,all_interpretable=complete,cleanup=clean,new_closures=0,online_attempts=0,no_M7=True))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in (*SRC,PROTO,REG,START,CAP,PRED,DEC)},
        external={output(r['ep']).name:r['sha'] for r in caps}))
    print(status,[(r['kind'],r['second_valid_gap'],r['second_contacts'],r['second_segments'],r['holes'],r['fid'],r['candidate']) for r in out],v.sha(MAN))


if __name__=='__main__':{'plan':plan,'capture':capture,'predict':predict,'score':score}[sys.argv[1]]()
