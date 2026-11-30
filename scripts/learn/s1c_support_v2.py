"""D_train CAD feature selection on paired, already verified replay sidecars."""
import argparse
from collections import defaultdict
import json

import numpy as np
from scipy.spatial.transform import Rotation

import stage1_amendment_io as io
from stage1_amendment_io import data
import s1c_features_v1 as old
from diagnose_stage1_v2 import frame_bundle

RUN = io.ROOT/'s1c_detector_v2'
KEEP = (0,1,3,6,8,4,7)
BASE = [old.NAMES[i] for i in KEEP]
REPLAY_SHA = 'e8830ecf4a6ef69ca8e57a2d5ad92ed1ebc99007af3b4f85865f657becb40e62'


def library(cad):
    prior,sides = old.landmarks(cad)
    pool = []
    for s,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
        v,f = cad[key+'_V'],cad[key+'_F']
        tri = v[f]
        normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        normal *= np.sign(np.sum(tri[:,0]*normal))
        normals = np.zeros_like(v)
        for axis in f.T:
            np.add.at(normals,axis,normal)
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
        for frac in (.25,.48,.80,.92):
            near = np.where(abs(v[:,1]-frac*v[:,1].max())<.0006)[0]
            for face in (-1,1):
                idx = int(near[np.argmax(face*v[near,2])])
                if min(np.linalg.norm(v[idx]-p) for p in prior[sides==s])<.00065:
                    continue
                pool.append(dict(name=f'{key}_v{idx}',side=s,vertex=idx,
                                 xyz=v[idx].tolist(),normal=normals[idx].tolist()))
    return list({p['name']:p for p in pool}.values())


def extra_labels(pool,a,prefix,k):
    Y,theta = a['label_yaw_M'],float(a['label_jaw_rad'])
    rot = a[prefix+'cam_R'].T@Y[:3,:3]
    t = (Y[:3,3]-a[prefix+'cam_t'])@a[prefix+'cam_R']
    side = np.array([p['side'] for p in pool])
    jaw = Rotation.from_rotvec(np.column_stack((side*0.,side*0.,side*theta/2)))
    # 420179 pin location in the verified yaw frame, in metres.
    xyz = (jaw.apply([p['xyz'] for p in pool])+[0.,.00245,0.])@rot.T+t
    normals = jaw.apply([p['normal'] for p in pool])@rot.T
    uv = old.project(xyz,k)
    ok = (xyz[:,2]>0)&(np.sum(normals*xyz,axis=1)<0)&(uv>=1).all(1)&(uv<data.SIZE-1).all(1)
    x,y = np.rint(np.where(ok[:,None],uv,0)).astype(int).T
    crop,_ = data.native_crop(a[prefix+'intrinsics'])
    depth = a[prefix+'depth'][crop]
    supported = np.zeros(len(pool),bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            d = depth[y+dy,x+dx]
            supported |= (d>0)&(abs(d-xyz[:,2])<=.0005)
    return np.where((ok&supported)[:,None],uv,0).astype('f4'),ok&supported


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train',),default='D_train')
    io.bind(p.parse_args().split)
    eps = data.split_manifest('D_train')
    storage = eps[0]['folder'].parents[2]
    replay = io.read(data.checked(io.ROOT/'s1c_replay_v1/replay.json',REPLAY_SHA))
    cad = io.cutter(storage)
    if not np.allclose(cad['hinge_Y'],[0,.00245,0],atol=1e-9):
        raise ValueError('unsupported hinge')
    pool = library(cad)
    names = BASE+[p['name'] for p in pool]
    ids = [int(key) for key in replay['verified']]
    RUN.mkdir(exist_ok=False)
    root = storage/'_s1c_detector_v2'
    root.mkdir(exist_ok=False)
    reg = RUN/'selection_registration.json'
    io.write(reg,dict(amendment_sha256=io.SIGNED,scope='420179 D_train only',indices=ids,base=BASE,
        replay_sha256=REPLAY_SHA,cad_sha256=io.CAD_SHA,candidates=pool,
        selection='Top two by minimum Main/HD visible count, tie by name, at least 25% of loaded frames '
        'and 8 episodes in each camera; added points on same blade separated by >=0.8mm. '
        'Outward CAD normal faces camera and 3x3 raw surface corroborated within 0.5mm. At least one required.',
        source_sha256=io.sources('s1c_support_v2.py','s1c_features_v1.py','diagnose_stage1_v2.py','stage1_amendment_io.py')))
    rows,receipts = defaultdict(list),[]
    for index in ids:
        ep = eps[index]
        bundles = defaultdict(list)
        for n,r,a,label,shaft,_ in frame_bundle(ep,index,replay,storage):
            if n<ep['reference']:
                continue
            for prefix,v in zip(('','hd_'),data.VIEWS):
                rgb,z,k = io.decoded(a,r,v)
                xy,vis,mask = old.supervision(a,label,shaft,cad,prefix)
                ex,ev = extra_labels(pool,a,prefix,k)
                ok = np.r_[vis[list(KEEP)],ev]
                rows[v].append((index,ok))
                bundles[v].append(dict(rgb=rgb,z=z,points=np.vstack((xy[list(KEEP)],ex)),ok=ok,mask=mask))
        for v,b in bundles.items():
            file = root/f'ep{index:05d}_{v}.npz'
            with file.open('xb') as f:
                np.savez(f,**{k:np.stack([s[k] for s in b]) for k in b[0]})
            receipts.append(dict(file=file.name,sha256=data.sha(file),frames=len(b),index=index,view=v))
    counts = {v:{n:dict(visible=sum(int(ok[i]) for _,ok in rs),total=len(rs),
                episodes=len({j for j,ok in rs if ok[i]})) for i,n in enumerate(names)} for v,rs in rows.items()}
    selected = []
    for item in sorted(pool,key=lambda x:(-min(counts[v][x['name']]['visible'] for v in data.VIEWS),x['name'])):
        vs = [counts[v][item['name']] for v in data.VIEWS]
        if (all(c['visible']>=.25*c['total'] and c['episodes']>=8 for c in vs) and
            all(p['side']!=item['side'] or np.linalg.norm(np.subtract(p['xyz'],item['xyz']))>=.0008 for p in selected)):
            selected.append(item)
        if len(selected)==2:
            break
    io.write(RUN/'label_support_v2.json',dict(registration_sha256=data.sha(reg),counts=counts,selected=selected,
             passed=bool(selected),features=BASE+[s['name'] for s in selected],columns=names,receipts=receipts))
    print('selected',[p['name'] for p in selected],flush=True)
    if not selected:
        raise ValueError('no supported extra CAD point; detector fit blocked')


if __name__=='__main__':
    main()
