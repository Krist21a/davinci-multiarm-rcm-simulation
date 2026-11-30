"""CAD-only labels, rendered foreground and exhaustive yaw-vertex support on original D_train."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import s1c_features_v1 as old
from markerless_tool_reader_v2 import articulated, material
from s1c_support_v2 import BASE, extra_labels
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io

RUN = io.ROOT/'s1c_detector_v3'
BASE_NAMES = BASE[2:]
LEGACY = io.ROOT/'s1c_detector_v2/label_support_v2.json'


def normals(points,faces):
    tri = points[faces]
    n = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n *= np.sign(np.sum(n*tri[:,0]))
    v = np.zeros_like(points)
    for ids in faces.T:
        np.add.at(v,ids,n)
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-20)


def supervision(a,prefix,cad,selected,yaw_norm):
    intr = a[prefix+'intrinsics']
    crop,k = data.native_crop(intr)
    raw = a[prefix+'depth'][crop]
    Y = a['label_yaw_M']
    R = a[prefix+'cam_R'].T@Y[:3,:3]
    t = (Y[:3,3]-a[prefix+'cam_t'])@a[prefix+'cam_R']
    angle = float(a['label_jaw_rad'])
    yaw = cad['yaw_mesh_V']@R.T+t
    zy = old.raster(yaw,cad['yaw_mesh_F'],k)
    zj = old.jaws_depth(cad,R,t,angle,k)
    rz = np.minimum(zy,zj)
    rendered = np.isfinite(rz)
    raw_valid = (raw>0)&np.isfinite(raw)&(raw<=intr[3])
    supported = raw_valid&(abs(raw-rz)<=.0005)
    yaw_surface = supported&np.isfinite(zy)&(zy<=zj+1e-7)
    jaw_surface = supported&np.isfinite(zj)&(zj<=zy+1e-7)
    mask = np.full(raw.shape,255,np.uint8)
    mask[raw_valid&~ndimage.binary_dilation(rendered)] = 0
    mask[supported] = 1
    pts,side = material(cad,selected)
    jaws = articulated(pts,side,cad['hinge_Y'],angle)@R.T+t
    xyz = np.vstack((jaws,yaw))
    uv = old.project(xyz,k)
    inside = (xyz[:,2]>0)&(xyz[:,2]<intr[3])&(uv>=1).all(1)&(uv<data.SIZE-1).all(1)
    x,y = np.rint(np.where(inside[:,None],uv,0)).astype(int).T
    vis = np.zeros(len(uv),bool)
    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
        ix,iy = x+dx,y+dy
        surface = np.r_[jaw_surface[iy[:len(jaws)],ix[:len(jaws)]],yaw_surface[iy[len(jaws):],ix[len(jaws):]]]
        vis |= surface&(abs(raw[iy,ix]-xyz[:,2])<=.0005)
    vis &= inside
    vis[0] = inside[0]&jaw_surface[y[0],x[0]]
    _,w = extra_labels(selected,a,prefix,k)
    vis[len(jaws)-len(w):len(jaws)] &= w
    vis[len(jaws):] &= ((yaw_norm@R.T)*yaw).sum(1)<0
    return mask,np.where(inside[:,None],uv,0).astype('f4'),vis


def one(ep):
    if ep['split']!='D_train':
        raise PermissionError('training split only')
    storage = ep['folder'].parents[2]
    cad = io.cutter(storage)
    selected = io.read(LEGACY)['selected']
    vnorm = normals(cad['yaw_mesh_V'],cad['yaw_mesh_F'])
    rows = {v:[] for v in data.VIEWS}
    for rec in ep['frames']:
        with np.load(data.checked(ep['folder']/rec['name'],rec['sha256']),allow_pickle=False) as a:
            for view,prefix in zip(data.VIEWS,('','hd_')):
                mask,xy,ok = supervision(a,prefix,cad,selected,vnorm)
                rgb,z,k = io.decoded(a,rec,view)
                rows[view].append(dict(rgb=rgb,z=z,k=k,mask=mask,xy=xy,ok=ok))
    receipts = []
    for view,b in rows.items():
        path = storage/'_s1c_detector_v3'/f"ep{ep['index']:05d}_{view}.npz"
        with path.open('xb') as f:
            np.savez(f,**{k:np.stack([r[k] for r in b]) for k in b[0]})
        counts = np.stack([r['ok'] for r in b])
        receipts.append(dict(index=ep['index'],view=view,file=path.name,sha256=data.sha(path),reference=ep['reference'],
             frames=len(b),frame_sha256=io.fingerprint(ep['frames']),all_positive=counts.sum(0).tolist(),
             loaded_positive=counts[ep['reference']:].sum(0).tolist(),
             all_sheet_positive=counts[[r['has_sheet'] for r in ep['frames']]].sum(0).tolist(),
             sheet_frames=sum(r['has_sheet'] for r in ep['frames'])))
    return receipts


def select(cad,base,rows):
    names=base+[f'yaw_v{i}' for i in range(len(cad['yaw_mesh_V']))]
    counts = {}
    for view in data.VIEWS:
        rs = [r for r in rows if r['view']==view]
        n = sum(r['frames'] for r in rs)
        loaded = sum(r['frames']-r['reference'] for r in rs)
        all_c,loaded_c,sheet_c = [np.sum([r[key] for r in rs],axis=0) for key in ('all_positive','loaded_positive','all_sheet_positive')]
        episodes = (np.array([r['loaded_positive'] for r in rs])>0).sum(0)
        counts[view] = {k:dict(positive=int(all_c[j]),frames=n,loaded_positive=int(loaded_c[j]),loaded_frames=loaded,
             loaded_fraction=float(loaded_c[j]/loaded),loaded_positive_episodes=int(episodes[j]),
             sheet_positive=int(sheet_c[j]),sheet_frames=sum(r['sheet_frames'] for r in rs)) for j,k in enumerate(names)}
    selected = []
    verts = cad['yaw_mesh_V']
    for i in sorted(range(len(verts)),key=lambda i:(-min(counts[v][names[len(base)+i]]['loaded_fraction'] for v in data.VIEWS),i)):
        both = [counts[v][names[len(base)+i]] for v in data.VIEWS]
        if (all(c['loaded_fraction']>=.25 and c['loaded_positive_episodes']>=80 for c in both)
                and all(np.linalg.norm(verts[i]-verts[j])>=.00065 for j in selected)):
            selected.append(i)
        if len(selected)==4:
            break
    return selected,counts,names


def main():
    err.bind('D_train')
    eps = data.split_manifest('D_train')
    storage = eps[0]['folder'].parents[2]
    cad = io.cutter(storage)
    ref = io.read(LEGACY)['selected']
    base = BASE_NAMES+[p['name'] for p in ref]
    RUN.mkdir(exist_ok=False)
    (storage/'_s1c_detector_v3').mkdir(exist_ok=False)
    reg = RUN/'selection_registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,cad_sha256=io.CAD_SHA,old_support_sha256=data.sha(LEGACY),
            split='D_train',indices=list(range(320)),base=base,yaw_bbox_mm=(1000*np.ptp(cad['yaw_mesh_V'],axis=0)).tolist(),
            selection='All CAD yaw vertices. Outward face normal, correct exposed part of full CAD z-buffer, '
            'raw-label surface within 0.5mm in 3x3. Rank by minimum across cameras loaded positive fraction; '
            'require >=25% and >=80 distinct positive episodes in each camera, >=0.65mm between selected stations. '
            'Need 3-4 stable points; no training on absent supervision. All exposures cached; report I0-to-end separately.',
            source_sha256=io.sources('s1c_support_v3.py','stage1_errata_v1_2.py','s1c_support_v2.py',
                        'markerless_tool_reader_v2.py','s1c_features_v1.py','stage1_amendment_io.py')))
    receipts = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,rs in enumerate(pool.map(one,eps),1):
            receipts.extend(rs)
            if i%32==0:
                print(f'D_train tool labels: {i}/320',flush=True)
    if len({(r['index'],r['view']) for r in receipts})!=640:
        raise ValueError('incomplete label cache')
    selected,counts,names = select(cad,base,receipts)
    io.write(RUN/'cache.json',dict(receipts=[{k:v for k,v in r.items() if k not in
             ('all_positive','loaded_positive','all_sheet_positive')} for r in receipts]))
    io.write(RUN/'label_support_v3.json',dict(registration_sha256=data.sha(reg),cache_sha256=data.sha(RUN/'cache.json'),
             passed=len(selected)>=3,yaw_vertices=selected,columns=names,features=base+[f'yaw_v{i}' for i in selected],
             retained_jaws=ref,counts=counts))
    print('qualified yaw vertices:',selected,flush=True)


if __name__=='__main__':
    main()
