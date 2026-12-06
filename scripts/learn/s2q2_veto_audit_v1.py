"""Retrospective calibration-only veto attribution, not model evaluation."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import render_twin_unprinted as twin
import s2q2_run_v1_1 as parent
from s2q2_pipe_v1 import channel


v=parent.v
SELF=Path(__file__).resolve()
WORKER=SELF.with_name('s2q2_veto_witness_v1.py')
OUT=parent.OUT.with_name('s2q2_veto_witness_v1')
PROTO=parent.PROTO.with_name(OUT.name+'.json')
REG=OUT/'registration.json'
LOCK=OUT/'optical_pixels.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PARENT=parent.WRITES['calibrate'][-1]
PIN='6b795ea183af0d230da57d2da67e8ec389613c1a6322f93fabf76b6720c08327'
SRC=(SELF,WORKER,Path(twin.__file__))


def start(stage):
    rowpath=parent.WRITES['calibrate'][0];lockpath=parent.WRITES['calx'][1]
    allowed=[PARENT,v.q.OUT/'delivery_manifest.json',v.q.PROTO,parent.INDEX,lockpath,PROTO,REG]
    outputs={'plan':[PROTO,REG],'witness':[LOCK],'attribute':[DEC,MAN]}[stage]
    if stage=='attribute':allowed.extend([LOCK,rowpath])
    caps=v.restrict(v.ROOT,v.EXT,[*allowed,*outputs],outputs,[OUT] if stage=='plan' else [])
    m=v.read(v.CHECK(PARENT,PIN))
    for path in parent.SRC:v.CHECK(path,m['files'][v.KEY(path)])
    data=v.read(v.CHECK(v.q.OUT/'delivery_manifest.json',v.qb.Q1))
    jobs=v.read(v.CHECK(v.q.PROTO,data['files'][v.KEY(v.q.PROTO)]))['jobs']
    ix=v.read(v.CHECK(parent.INDEX,m['files'][v.KEY(parent.INDEX)]))['cal']
    locks=v.read(v.CHECK(lockpath,m['files'][v.KEY(lockpath)]))['rows']
    rows=[(r,f) for r,f in zip(ix,locks,strict=True) if r['band_id']==1]
    assert len(rows)==32 and len({r['family'] for r,_ in rows})==16 and all(
        r['ep']==f['ep'] and r['set']=='q1' and r['row']==9 and jobs[r['ep']]['split']=='calibration' and
        jobs[r['ep']]['guide_band_m']==.0005 for r,f in rows)
    if stage!='plan':
        p=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert p['parent']==PIN and p['sources']=={v.KEY(path):v.sha(path) for path in SRC}
    return caps,m,data,rows


def plan():
    start('plan');assert not OUT.exists() and not PROTO.exists();OUT.mkdir()
    v.put(PROTO,dict(parent=PIN,sources={v.KEY(path):v.sha(path) for path in SRC},
        cohort='All 32 band 0.0005 Q1 calibration episodes, row 9, existing Q2.1 uncut and current REVIEW. Not only the five failures. Already released development only. No Q3 access, new collection, fitting, threshold change or controller.',
        witness='Trace actual unchanged aperture and bank_level locals at return. Lock component pixels, bank support neighborhoods/levels, offending pixels and optical landmarks in crop coordinates before reading scorer geometry/native depth. Require consistency with every original refusal/non-refusal.',
        attribution='At the exact frozen optical pixels, compare measured vs native depth with the SAME valid support, including bank median recomputation. Check actual threshold on float32. Attribute each offending ray using closest alive sheet triangle (frozen twin topology and pixel-center projection); compare hit depth to saved native depth with renderer 1.5 mm agreement rule. Report material row/col/face and residual; sheet-only hits do not identify foreign objects. No truth or native depth is available to the optical worker; no alternate classifications.',
        holdout_access=False,no_M7=True,online_attempts=0))
    v.put(REG,dict(parent=PIN,protocol=v.sha(PROTO)))


def witness():
    caps,_,m,rows=start('witness');out=[]
    with channel(v.optical.PY,WORKER) as request:
        for r,f in rows:
            folder,rec=v.input_receipt(caps,m,r);idx=folder/'sensors.json';caps.add(idx)
            fs=v.read(v.CHECK(idx,rec['sensors']));v.optical.d.review_pair(fs);a,b=fs[1],fs[9]
            assert f['shas'][1:]==[b['sha256'],a['sha256']] and np.array_equal(a['K'],b['K'])
            assert all(np.allclose(a[k],b[k],atol=1e-7,rtol=0) for k in ('R','t'))
            imgs=[]
            for fr in (a,b):
                caps.add(folder/fr['file']);im,z=v.optical.d.algorithm.pixels(folder,fr)
                imgs.append((im[224:736,384:896],z[224:736,384:896]))
            w=request(b['K'][2],imgs);expected=f['reasons'][0]
            assert expected==(None if w['reason'] is None else 'aperture:'+w['reason'])
            out.append(dict(ep=r['ep'],family=r['family'],packet=b['sha256'],**w))
    v.put(LOCK,dict(protocol=v.sha(PROTO),worker_exited=True,rows=out))


def hit(uv,nodes,edges,r,t,k):
    alive={(min(a,b),max(a,b)):live for a,b,live in edges}
    pts=(nodes.reshape(-1,3)-t)@r
    assert pts.shape==(14*24,3) and (pts[:,2]>0).all()
    pixels=k[:2]*.5-k[2]*pts[:,:2]/pts[:,2,None];p=uv+.5
    depth=float('inf');face=None
    for i,(ids,keys) in enumerate(twin._SURFACE_TRIS):
        if not all(alive.get(key,0) for key in keys):continue
        faceid=list(ids);z=pts[faceid,2]
        if not ((z>1e-4)&(z<k[3])).all():continue
        origin,a,b=pixels[faceid];a=a-origin;b=b-origin
        det=a[0]*b[1]-a[1]*b[0]
        if abs(det)<1e-9:continue
        dx,dy=p-origin
        f=(dx*b[1]-dy*b[0])/det;g=(a[0]*dy-a[1]*dx)/det
        bary=np.array([1-f-g,f,g])
        if bary.min() < -1e-6:continue
        value=1/(bary@(1/z))
        if value<depth:
            depth=value;face=(1+(i//2)//23,(i//2)%23,i%2)
    return depth,face


def attribute():
    caps,m,data,rs=start('attribute')
    labels=v.read(v.CHECK(parent.WRITES['calibrate'][0],m['files'][v.KEY(parent.WRITES['calibrate'][0])]))['rows']
    labels={r['ep']:r for r in labels if r['band_id']==1}
    lock=v.read(LOCK);assert lock['protocol']==v.sha(PROTO) and lock['worker_exited']
    results=[]
    for w,(r,_) in zip(lock['rows'],rs,strict=True):
        i=r['ep'];label=labels[i];assert i==w['ep'] and label['review']==w['packet']
        folder,rec=v.input_receipt(caps,data,r)
        idx=folder/'sensors.json';caps.add(idx);f=v.read(v.CHECK(idx,rec['sensors']))[9]
        path=folder/f['file'];caps.add(path)
        with np.load(v.CHECK(path,w['packet']),allow_pickle=False) as z:raw,actual,k=z['native_depth'],z['depth'],z['K']
        def sample(xy):
            x,y=(np.asarray(xy,dtype=int).reshape(-1,2)+[384,224]).T
            assert ((x>=384)&(x<896)&(y>=224)&(y<736)).all()
            return actual[y,x],raw[y,x]
        noisy_levels=[];native_levels=[]
        for bank in w['banks']:
            d,z=sample(bank['xy']);keep=d>0
            assert keep.sum()>=3 and np.all(z[keep]>0)
            noisy_levels.append(float(np.median(d[keep])));native_levels.append(float(np.median(z[keep])))
        assert noisy_levels==w['levels']
        xy=np.array(w['local']);d,z=sample(xy);keep=d>0
        threshold=max(noisy_levels)+.002;native_threshold=max(native_levels)+.002
        bad=keep&(d<=threshold);native_bad=keep&(z<=native_threshold)
        assert xy[bad].tolist()==w['veto']
        hits=[]
        if bad.any():
            hs=folder/'packet_hashes.json';caps.add(hs);ref=v.read(v.CHECK(hs,rec['packets']))[9]
            assert ref['serial']==9 and ref['scorer']=='scorer/edges_009.npz'
            path=folder/ref['scorer'];caps.add(path)
            with np.load(v.CHECK(path,ref['scorer_sha256']),allow_pickle=False) as geom:nodes,edges=geom['nodes'],geom['edges']
            for j in np.flatnonzero(bad):
                at=xy[j]+[384,224];dep,face=hit(at,nodes,edges,np.asarray(f['R']),np.asarray(f['t']),k)
                err=float((dep-z[j])*1000) if face is not None else None
                hits.append(dict(hd_xy=at.tolist(),face=face,sheet_minus_native_mm=err,
                    compatible_sheet=err is not None and abs(err)<=1.5,noisy_depth_mm=float(d[j])*1000,
                    native_depth_mm=float(z[j])*1000,noisy_clearance_mm=(float(d[j])-max(noisy_levels))*1000,
                    native_clearance_mm=(float(z[j])-max(native_levels))*1000))
        results.append(dict(ep=i,family=r['family'],cls=label['cls'],region_pixels=len(xy),valid=int(keep.sum()),
            veto_pixels=int(bad.sum()),native_veto_same_support=int(native_bad.sum()),both=int((bad&native_bad).sum()),
            bank_levels_mm=(1000*np.array(noisy_levels)).tolist(),native_levels_mm=(1000*np.array(native_levels)).tolist(),
            min_noisy_clearance_mm=(float(d[keep].min())-max(noisy_levels))*1000 if keep.any() else None,
            min_native_clearance_mm=(float(z[keep].min())-max(native_levels))*1000 if keep.any() else None,hits=hits))
    assert len(results)==32 and Counter(r['cls'] for r in results)=={'partial':16,'clean':16}
    cleanup=v.q.p1.process_check();assert cleanup['ok']
    v.put(DEC,dict(status='DESCRIPTIVE_CALIBRATION_VETO_AUDIT',rows=results,
        protocol=v.sha(PROTO),optical_lock=v.sha(LOCK),cleanup=cleanup,holdout_access=False,online_attempts=0))
    v.put(MAN,dict(parent=PIN,files={v.KEY(p):v.sha(p) for p in (*SRC,PROTO,REG,LOCK,DEC)}))
    print(v.sha(MAN),flush=True)


if __name__=='__main__':{'plan':plan,'witness':witness,'attribute':attribute}[sys.argv[1]]()
