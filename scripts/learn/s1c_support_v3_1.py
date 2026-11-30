"""Write-once jaw-only labels from D_train. Raw depth is used here only as an offline label."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

from check_raster_alignment_v3_1 import pose
from markerless_tool_reader_v2 import articulated, material, old
from raster_v3_1 import Jaws, RUN, STORE
from s1c_support_v3 import BASE_NAMES, LEGACY, normals
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import io, data


def require_oracle():
    proof = io.read(RUN/'oracle_probe_v3_1.json')
    reg = io.read(data.checked(RUN/'oracle_registration.json',proof['registration_sha256']))
    err.check(reg)
    data.checked(RUN/'raster_alignment_check.json',reg['alignment_sha256'])
    if not proof['passed'] or not all(proof['views'][v]['passed'] for v in data.VIEWS):
        raise ValueError('oracle qualification required')


def library(cad,retained):
    pts,side = material(cad,retained)
    base = articulated(pts,side,cad['hinge_Y'],0.)
    meta = []
    for s,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
        v = cad[key+'_V']
        norm = normals(v,cad[key+'_F'])
        separation = np.linalg.norm(v[:,None]+cad['hinge_Y']-base[None],axis=2).min(1)
        for idx in np.where(separation>=.0012)[0]:
            meta.append(dict(name=f'{key}_v{idx}',side=s,vertex=int(idx),xyz=v[idx].tolist(),
                        normal=norm[idx].tolist(),clearance_m=float(separation[idx])))
    return meta


def labels(a,pfx,cad,mesh,retained,pool):
    raw = a[pfx+'depth']
    crop,k = data.native_crop(a[pfx+'intrinsics'])
    raw = raw[crop].astype(float)
    A,b,angle = pose(a,pfx)
    parts = mesh.render(A,b,angle,k,separate=True)
    rz = np.minimum(*parts)
    rendered = np.isfinite(rz)
    known = np.isfinite(raw)&(raw>0)&(raw<=a[pfx+'intrinsics'][3])
    visible = known&rendered&(abs(raw-rz)<=.0005)
    mask = np.full(raw.shape,255,'u1')
    mask[known&~ndimage.binary_dilation(rendered)] = 0
    mask[visible] = 1
    pts,sides = material(cad,retained)
    pts = np.vstack((pts,[p['xyz'] for p in pool]))
    side = np.r_[sides,[p['side'] for p in pool]]
    cam = articulated(pts,side,cad['hinge_Y'],angle)@A.T+b
    uv = old.project(cam,k)
    inside = np.isfinite(uv).all(1)&(uv>=1).all(1)&(uv<data.SIZE-1).all(1)&(cam[:,2]>0)
    ix,iy = np.rint(np.where(inside[:,None],uv,0)).astype(int).T
    ok = np.zeros(len(cam),bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            x,y = ix+dx,iy+dy
            own = np.where(side>0,parts[0][y,x],parts[1][y,x])
            ok |= visible[y,x]&(own<=rz[y,x]+1.e-7)&(abs(raw[y,x]-cam[:,2])<=.0005)
    ok[0] = visible[iy[0],ix[0]]
    orient = np.array([p['normal'] for p in retained+pool])
    start = len(BASE_NAMES)
    n = articulated(orient,side[start:],np.zeros(3),angle)@A.T
    ok[start:] &= np.sum(n*cam[start:],axis=1)<0
    ok &= inside
    return mask,np.where(ok[:,None],uv,0).astype('f4'),ok


def one(arg):
    ep,receipts = arg
    if ep['split']!='D_train':
        raise ValueError('D_train only')
    root = ep['folder'].parents[2]
    cad = io.cutter(root)
    retained = io.read(LEGACY)['selected']
    pool = library(cad,retained)
    mesh = Jaws(cad)
    bundles = {v:[] for v in data.VIEWS}
    for r in ep['frames']:
        with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as archive:
            a = {k:archive[k] for k in ('depth','intrinsics','cam_R','cam_t','hd_depth','hd_intrinsics',
                                          'hd_cam_R','hd_cam_t','label_yaw_M','label_jaw_rad')}
            for v,p in zip(data.VIEWS,('','hd_')):
                bundles[v].append(labels(a,p,cad,mesh,retained,pool))
    include = [i>=ep['reference'] or all((bundles[v][i][0]==1).sum()>=2 for v in data.VIEWS)
               for i in range(len(ep['frames']))]
    out = []
    for v,rs in bundles.items():
        mask,xy,ok = [np.stack(vals) for vals in zip(*rs)]
        prior = receipts[v]
        name = f"ep{ep['index']:05d}_{v}.npz"
        h = io.fingerprint(ep['frames'])
        if prior['frame_sha256']!=h or name!=prior['file'] or len(ok)!=prior['frames']:
            raise ValueError('unbound cached decoded sensors')
        with np.load(data.checked(root/'_s1c_detector_v3'/name,prior['sha256']),allow_pickle=False) as a:
            with (STORE/name).open('xb') as f:
                np.savez(f,rgb=a['rgb'][include],z=a['z'][include],mask=mask[include],
                         xy=xy[include],ok=ok[include],frame_indices=np.flatnonzero(include))
        out.append(dict(file=name,sha256=data.sha(STORE/name),index=ep['index'],view=v,train_frames=sum(include),
                        frame_sha256=h,loaded=len(ok)-ep['reference'],loaded_positive=ok[ep['reference']:].sum(0).tolist(),
                        frames=len(ok),positive=ok.sum(0).tolist(),include=np.flatnonzero(include).tolist()))
    return out


def main():
    err.bind('D_train')
    require_oracle()
    eps = data.split_manifest('D_train')
    cad = io.cutter(STORE.parent)
    retained = io.read(LEGACY)['selected']
    retained_names = BASE_NAMES+[p['name'] for p in retained]
    pool = library(cad,retained)
    columns = retained_names+[p['name'] for p in pool]
    old_support = io.read(data.checked(io.ROOT/'s1c_detector_v3/label_support_v3.json',
                      'c37e3b3cfb8808e108986f77c3b446c7f8178b5cb32114453afde8084ea96345'))
    cache = io.read(data.checked(io.ROOT/'s1c_detector_v3/cache.json',old_support['cache_sha256']))
    previous = {(r['index'],r['view']):r for r in cache['receipts']}
    reg = RUN/'support_registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,oracle_sha256=data.sha(RUN/'oracle_probe_v3_1.json'),
        split='D_train',indices=list(range(320)),cad_sha256=io.CAD_SHA,previous_sensors=old_support['cache_sha256'],
        fixed_features=retained_names,candidates=len(pool),rendering='separately rasterized moving jaws only',
        selection='All CAD vertices >=1.2mm from every retained point in common closed yaw frame. Both '
        'cameras >=40% I0-to-end positive (normal facing camera, visible correct blade, 3x3 depth corroboration); '
        'greedy until four, minimum two. Prefer proximal/middle (heel through 60% of axial length), then '
        'largest minimum camera fraction, then vertex name. All new pairs >=1.2mm closed geometry. '
        'Same frame IDs in four domains; include every loaded frame, plus pre-reference frames with >=2 '
        'visible jaw surface pixels in BOTH cameras. Original RGB and registered decoded depth only for training.',
        source_sha256=io.sources('s1c_support_v3_1.py','raster_v3_1.py','s1c_support_v3.py',
                                   'markerless_tool_reader_v2.py','s1c_oracle_probe_v3_1.py')))
    rows = []
    with ProcessPoolExecutor(max_workers=3) as executor:
        for i,rs in enumerate(executor.map(one,[(ep,{v:previous[ep['index'],v] for v in data.VIEWS}) for ep in eps]),1):
            rows.extend(rs)
            if i%32==0:
                print(f'jaw labels {i}/320',flush=True)
    counts = {}
    for v in data.VIEWS:
        rs = [r for r in rows if r['view']==v]
        positive,lp = [np.sum([r[key] for r in rs],axis=0) for key in ('positive','loaded_positive')]
        n,loaded = sum(r['frames'] for r in rs),sum(r['loaded'] for r in rs)
        if len(rs)!=320 or n!=5286 or loaded!=3601:
            raise ValueError('wrong support denominators')
        counts[v] = {name:dict(n=n,positive=int(positive[j]),loaded=loaded,loaded_positive=int(lp[j]),
                               loaded_fraction=float(lp[j]/loaded)) for j,name in enumerate(columns)}
    def frequency(p):
        return min(counts[v][p['name']]['loaded_fraction'] for v in data.VIEWS)
    eligible = [p for p in pool if frequency(p)>=.4]
    selected = []
    for p in sorted(eligible,key=lambda p:(p['xyz'][1]>.6*cad['jaw_plus_V'][:,1].max(),-frequency(p),p['name'])):
        if all(np.linalg.norm(np.subtract(p['xyz'],q['xyz']))>=.0012 for q in selected):
            selected.append(p)
        if len(selected)==4:
            break
    io.write(RUN/'cache_v3_1.json',dict(receipts=[{k:v for k,v in r.items() if k not in ('positive','loaded_positive')}
                                                   for r in rows]))
    io.write(RUN/'label_support_v3_1.json',dict(registration_sha256=data.sha(reg),cache_sha256=data.sha(RUN/'cache_v3_1.json'),
             passed=len(selected)>=2,qualified_candidates=len(eligible),features=retained_names+[p['name'] for p in selected],
             columns=columns,retained=retained,selected=selected,counts=counts))
    print('selected',[p['name'] for p in selected],flush=True)
    if len(selected)<2:
        raise RuntimeError('too few supported independent jaw vertices')


if __name__=='__main__':
    main()
