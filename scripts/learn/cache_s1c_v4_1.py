"""D_train-only dual-mask, fixed-CAD-vertex cache. Sensor arrays come from verified decoded receipts."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

from check_raster_alignment_v3_1 import pose
from markerless_tool_reader_v2 import articulated, project
from raster_v3_1 import Jaws
from s1c_oracle_probe_v4_1 import CACHE, EPISODES, PROOF, RUN, SIGNED, TRAIN, bind, data, io, require_oracle
from s1c_support_v3 import normals

MANIFEST = RUN/'cache.json'
DIAG = io.ROOT/'s1c_detector_v3_1/diag_bias_and_gates_v3_2.json'
DIAG_HASH = '8fd7a04a79d9747c7a9811a7b7aaf619fcd189a13cd9690766fe64141d3c8f63'


def vertices(cad,features):
    xyz,normal,sides = [],[],[]
    ns = {k:normals(cad[k+'_V'],cad[k+'_F']) for k in ('jaw_plus','jaw_minus')}
    for item in features:
        key,idx = item['name'].split('_v')
        v = cad[key+'_V'][int(idx)]
        side = 1 if key=='jaw_plus' else -1
        if side!=item['side'] or not np.allclose(1000*(v+cad['hinge_Y']),item['xyz_closed_yaw_mm'],atol=1e-10,rtol=0):
            raise ValueError('unbound feature coordinate')
        xyz.append(v)
        normal.append(ns[key][int(idx)])
        sides.append(side)
    if len(xyz)!=32 or len({f['name'] for f in features})!=32:
        raise ValueError('expected exactly 32 distinct vertices')
    return np.array(xyz),np.array(normal),np.array(sides)


def masks(raw,rz,far):
    known = np.isfinite(raw)&(raw>0)&(raw<=far)
    render = np.isfinite(rz)
    visible = render&known&(abs(raw-rz)<=.0005)
    # Only unknown raw pixels may be ignored in visible supervision. Never ignore an occluded rendered jaw.
    strict = np.where(known|render,visible,255).astype('u1')
    amodal = np.where(render,1,np.where(ndimage.binary_dilation(render),255,0)).astype('u1')
    return strict,amodal


def labels(a,p,cad,mesh,pts,norm,side):
    intr = a[p+'intrinsics']
    crop,k = data.native_crop(intr)
    raw = a[p+'depth'][crop].astype(float)
    A,b,jaw = pose(a,p)
    parts = mesh.render(A,b,jaw,k,separate=True)
    rz = np.minimum(*parts)
    vis,amo = masks(raw,rz,intr[3])
    cam = articulated(pts,side,cad['hinge_Y'],jaw)@A.T+b
    n = articulated(norm,side,np.zeros(3),jaw)@A.T
    uv = project(cam,k)
    inside = (uv>=1).all(1)&(uv<data.SIZE-1).all(1)&(cam[:,2]>0)
    ix,iy = np.rint(np.where(inside[:,None],uv,0)).astype(int).T
    ok = np.zeros(len(cam),bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            x,y = ix+dx,iy+dy
            own = np.where(side>0,parts[0][y,x],parts[1][y,x])
            ok |= (vis[y,x]==1)&(own<=rz[y,x]+1.e-7)&(abs(raw[y,x]-cam[:,2])<=.0005)
    ok &= inside&(np.sum(n*cam,axis=1)<0)
    return vis,amo,np.where(ok[:,None],uv,0).astype('f4'),ok


def one(args):
    ep,features,priors = args
    if ep['split']!='D_train' or ep['index'] not in TRAIN|set(EPISODES):
        raise ValueError('foreign episode')
    base = ep['folder'].parents[2]
    if base!=CACHE.parent:
        raise ValueError('unexpected archive')
    cad = io.cutter(base)
    geometry = vertices(cad,features)
    mesh = Jaws(cad)
    groups = {v:[] for v in data.VIEWS}
    for r in ep['frames']:
        with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as f:
            a = {key:f[key] for key in ('intrinsics','cam_R','cam_t','depth','hd_intrinsics','hd_cam_R','hd_cam_t',
                                        'hd_depth','label_yaw_M','label_jaw_rad')}
        for v,p in zip(data.VIEWS,('','hd_')):
            groups[v].append(labels(a,p,cad,mesh,*geometry))
    rows = []
    for v in data.VIEWS:
        r = priors[v]
        name = f"ep{ep['index']:05d}_{v}.npz"
        if r['file']!=name or r['frame_sha256']!=io.fingerprint(ep['frames']) or r['frames']!=len(groups[v]):
            raise ValueError('foreign decoded sensor cache')
        vis,amo,xy,ok = map(np.stack,zip(*groups[v]))
        with np.load(data.checked(base/'_s1c_detector_v3'/name,r['sha256']),allow_pickle=False) as f:
            rgb,z = f['rgb'],f['z']
        if rgb.shape!=(*vis.shape,3) or z.shape!=vis.shape or not np.isfinite(z).all():
            raise ValueError('invalid decoded sensors')
        with (CACHE/name).open('xb') as f:
            np.savez(f,rgb=rgb,z=z,visible=vis,amodal=amo,xy=xy,ok=ok)
        rows.append(dict(file=name,sha256=data.sha(CACHE/name),index=ep['index'],view=v,
                         frames=len(xy),frame_sha256=r['frame_sha256'],reference=ep['reference'],
                         role='fit' if ep['index'] in TRAIN else 'held_out',positive=ok.sum(0).tolist()))
    return rows


def main():
    bind()
    require_oracle()
    eps = data.split_manifest('D_train')
    feat = io.read(data.checked(DIAG,DIAG_HASH))['feature_sets']['32']['features']
    old = io.ROOT/'s1c_detector_v3'
    sup = io.read(data.checked(old/'label_support_v3.json','c37e3b3cfb8808e108986f77c3b446c7f8178b5cb32114453afde8084ea96345'))
    priors = {(r['index'],r['view']):r for r in io.read(data.checked(old/'cache.json',sup['cache_sha256']))['receipts']}
    CACHE.mkdir(exist_ok=False)
    reg = RUN/'cache_registration.json'
    io.write(reg,dict(amendment_sha256=SIGNED,oracle_sha256=data.sha(PROOF),diagnostic_sha256=DIAG_HASH,
                      previous_sensor_receipts_sha256=sup['cache_sha256'],train=sorted(TRAIN),held_out=sorted(EPISODES),
                      features=feat,source_sha256=io.sources('cache_s1c_v4_1.py','s1c_support_v3.py')))
    receipts = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,rs in enumerate(pool.map(one,[(ep,feat,{v:priors[ep['index'],v] for v in data.VIEWS}) for ep in eps]),1):
            receipts.extend(rs)
            if i%32==0:
                print('cache',i,'/320',flush=True)
    for v in data.VIEWS:
        rs = [r for r in receipts if r['view']==v]
        if (len(rs)!=320 or sum(r['frames'] for r in rs)!=5286 or
                sum(r['frames'] for r in rs if r['role']=='held_out')!=271):
            raise ValueError('cache denominator mismatch')
    io.write(MANIFEST,dict(registration_sha256=data.sha(reg),receipts=receipts))


if __name__=='__main__':
    main()
