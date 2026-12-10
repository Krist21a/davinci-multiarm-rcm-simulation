"""Training targets / downstream independent scores. Never imported by either optical reader."""
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
from scipy import ndimage

import s2u3a_io_v1 as io
from audit_keypoints import point_status
from cache_s1c_v4_1 import masks,vertices
from check_raster_alignment_v3_1 import pose
from markerless_tool_reader_v2 import articulated,project
from raster_v3_1 import kernel
from s2u3a_detector_world_b import native_crop,Jaws
from s2u3a_sensors_v1 import read_stream
from train_s2a4_outboard import ANCHORS,EDGES,FACES


def geometry():
    with np.load(io.checked(io.CAD,io.PINS[io.CAD]),allow_pickle=False) as a:
        cad={k[7:]:a[k] for k in a.files if k.startswith('420179_')}
    features=io.read(io.DET/'cache_registration.json')['features']
    return cad,features,vertices(cad,features)


def sphere_hit(uv,target_z,raw,k,centre):
    if centre is None or not len(uv): return np.zeros(len(uv),bool)
    # Parameterize each ray by axial z, not Euclidean range, to match the raw sensor.
    ray=np.column_stack(((k[2:]-uv)/k[:2],np.ones(len(uv))))
    aa=(ray*ray).sum(1);bb=ray@centre;disc=bb*bb-aa*(centre@centre-.002**2)
    near=(bb-np.sqrt(np.maximum(disc,0)))/aa
    return (disc>=0)&(near>0)&(near<target_z-.0005)&(abs(raw-near)<=.0005)


def jaw_labels(a,m,f,v,geo,mesh):
    cad,features,(points,norm,side)=geo;p='' if v=='main' else 'hd_'
    intr=a[p+'intrinsics'];sl,k=native_crop(intr);depth=a[p+'depth'];raw=depth[sl]
    A,b,jaw=pose(a,p);parts=mesh.render(A,b,jaw,k,separate=True);rz=np.minimum(*parts)
    visible,amodal=masks(raw,rz,intr[3])
    R,t=a[p+'cam_R'],a[p+'cam_t'];tcp=(a['label_tcp_M'][:3,3]-t)@R
    centre=None if f['obstacle_step'] is None else (np.array(m['obstacle_positions'][f['obstacle_step']]['position'])-t)@R
    yy,xx=np.nonzero(np.isfinite(rz));jp=sphere_hit(np.column_stack((xx,yy)),rz[yy,xx],raw[yy,xx],k,centre)
    cam=articulated(points,side,cad['hinge_Y'],jaw)@A.T+b
    normal=articulated(norm,side,np.zeros(3),jaw)@A.T;uv=project(cam,k)
    ons=(uv>=1).all(1)&(uv<raw.shape[0]-1).all(1)&(cam[:,2]>0)
    ix,iy=np.rint(np.where(ons[:,None],uv,0)).astype(int).T
    ok=np.zeros(32,bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            x=np.clip(ix+dx,0,raw.shape[1]-1);y=np.clip(iy+dy,0,raw.shape[0]-1)
            own=np.where(side>0,parts[0][y,x],parts[1][y,x])
            ok|=(visible[y,x]==1)&(own<=rz[y,x]+1e-7)&(abs(raw[y,x]-cam[:,2])<=.0005)
    blocked_feature=ons&sphere_hit(np.column_stack((ix,iy)),cam[:,2],raw[iy,ix],k,centre)
    ok&=ons&((normal*cam).sum(1)<0)&~blocked_feature
    tips=np.stack([cad[q+'_V'][cad[q+'_V'][:,1].argmax()] for q in ('jaw_plus','jaw_minus')])
    tips=np.vstack((tcp,articulated(tips,np.array([1,-1]),cad['hinge_Y'],jaw)@A.T+b))
    pix=np.rint(project(tips,k)).astype(int);valid=(pix>=0).all(1)&(pix<raw.shape[0]).all(1)
    x,y=np.clip(pix,0,raw.shape[0]-1).T
    tip_hits=valid&sphere_hit(pix,tips[:,2],raw[y,x],k,centre)
    _,status=point_status(tcp,depth,intr)
    return dict(visible=visible,amodal=amodal,xy=np.where(ok[:,None],uv,0).astype('f4'),ok=ok,
                explicit=bool(jp.any() or tip_hits.any()),jaw_sphere_pixels=int(jp.sum()),tip_hits=tip_hits.tolist(),
                sphere_hidden_features=int(blocked_feature.sum()),status=status,tcp=tcp)


def sheet_labels(a,p,z,k,jaw,rgb):
    cam=(a['label_nodes'].reshape(-1,3)-a[p+'cam_t'])@a[p+'cam_R']
    edges=a['label_tissue_alive'].reshape(-1,3);live=edges[edges[:,2]>0,:2].astype(int)
    active=np.all(np.isin(EDGES,live.min(1)*336+live.max(1)),axis=1)
    q=1./cam[:,2];uv=project(cam,k);truth=np.full(z.shape,np.inf)
    kernel()(np.ascontiguousarray(np.column_stack((uv,q))),np.ascontiguousarray(FACES[active]),int(active.sum()),z.shape[1],z.shape[0],0.,truth)
    inside=np.isfinite(truth);valid=np.isfinite(z)&(z>0);m=np.where(valid,0,255).astype('u1')
    m[ndimage.binary_dilation(inside)]=255;sheet=inside&valid&(abs(z-truth)<.003);m[sheet]=1
    im=rgb.astype('i2');metal=(im.max(2)-im.min(2)<=25)&(im.max(2)>35)
    m[(inside&valid&(z<truth-.003)&metal)|((jaw==1)&valid&~sheet)]=2
    pts=uv[ANCHORS];on=(pts>=0).all(1)&(pts<=z.shape[0]-1).all(1)&(cam[ANCHORS,2]>0)
    x,y=np.rint(np.where(on[:,None],pts,0)).astype(int).T
    seen=on&valid[y,x]&(abs(z[y,x]-cam[ANCHORS,2])<.003)
    # Certified sheet-free native corner tile for training negatives, not a removed-sheet rendering.
    bg=None
    for by,bx in ((0,0),(0,z.shape[1]-64),(z.shape[0]-64,0),(z.shape[0]-64,z.shape[1]-64)):
        if not inside[by:by+64,bx:bx+64].any():
            bg=[by,bx];break
    return m[2::4,2::4],np.where(seen[:,None],pts,0).astype('f4'),seen,bg


def init():
    global GUARD,GEO,MESH
    GUARD=io.start('cache');GEO=geometry();MESH={v:Jaws(GEO[0],s) for v,s in zip(io.VIEWS,(384,512))}


def prep(arg):
    m,mhash=arg;e=m['episode'];index=e['index'];buffers={v:{} for v in io.VIEWS};cert={}
    for j,f in enumerate(m['frames']):
        with io.packet(GUARD,m,f) as a:
            for v,p in zip(io.VIEWS,('','hd_')):
                rgb,z,intr=read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                sl,k=native_crop(intr);d=jaw_labels(a,m,f,v,GEO,MESH[v])
                mask,xy,seen,bg=sheet_labels(a,p,a[p+'depth'][sl],k,d['visible'],rgb[sl])
                if f['role']=='loaded_ref': assert bg is not None;cert[v]=bg
                for name,value in dict(rgb=rgb[sl],z=z[sl],k=k,mask=mask,station=xy,station_ok=seen,
                    visible=d['visible'],amodal=d['amodal'],xy=d['xy'],ok=d['ok']).items():
                    buffers[v].setdefault(name,[]).append(value.copy())
    rec={}
    for v in io.VIEWS:
        path=io.CACHE/f'ep{index:05d}_{v}.npz'
        with path.open('xb') as h: np.savez(h,**{k:np.stack(x) for k,x in buffers[v].items()})
        rec[v]=dict(name=path.name,sha256=io.sha(path),bg=cert[v])
    return dict(index=index,manifest_sha256=mhash,roles=[f['role'] for f in m['frames']],views=rec)


def cache():
    g=io.start('cache')
    paths=[io.HERE/n for n in ('s2u3a_supervision_v1.py','s2u3a_sensors_v1.py','s2u3a_detector_world_b.py')]
    io.put(io.OUT/'cache_registration.json',dict(protocol_sha256=io.sha(io.PROTO),sources={io.key(p):io.sha(p) for p in paths}))
    with ProcessPoolExecutor(2,initializer=init) as pool:
        rows=[]
        for r in pool.map(prep,io.episodes(g,'D2_train')):
            rows.append(r)
            if len(rows)%20==0: print('train cache',len(rows),flush=True)
    assert sum(len(r['roles']) for r in rows)==2797 and len(rows)==160
    io.put(io.OUT/'cache.json',dict(rows=rows,registration=io.sha(io.OUT/'cache_registration.json')))


if __name__=='__main__': cache()
