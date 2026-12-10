"""Native D2_train inputs and independently depth-corroborated weak supervision."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import s2u3b_protocol as c
import markerless_stage1_supervision as sup
from check_raster_alignment_v3_1 import pose
from raster_v3_1 import kernel
from seam_damage_v2 import DamageBaseline, KEYS
from s2u3a_detector_world_b import Jaws, bind, native_crop
from s2u3a_sensors_v1 import read_stream
from train_s2a4_outboard import EDGES, FACES

ROWS = [0,2,4,6,8,10]
BASE = DamageBaseline(np.column_stack((KEYS,np.ones(len(KEYS),int))))


def init():
    global guard, jaws, targets
    guard=c.start('cache')
    with np.load(c.checked(c.io.CAD,c.io.PINS[c.io.CAD]),allow_pickle=False) as a:
        cad={n[7:]:a[n] for n in a.files if n.startswith('420179_')}
    jaws={};targets={}
    for v,size in zip(c.VIEWS,(384,512)):
        jaws[v]=Jaws(cad,size)
        targets[v]=bind(sup.sheet_targets,SIZE=size,native_crop=native_crop,
            pixel_hits=bind(sup.pixel_hits,SIZE=size),_pixel_indices=bind(sup._pixel_indices,SIZE=size))


def encode(m,h):
    e=m['episode']; assert e['split']=='D2_train'
    arrays={v:defaultdict(list) for v in c.VIEWS};prefix=[]
    for f in m['frames']:
        with c.io.packet(guard,m,f) as a:
            edges=a['label_tissue_alive'].reshape(-1,3)
            ktrue=int(BASE.score(edges)['prefix_rows'])
            assert ktrue==f['prefix_mm']==int(a['label_prefix_mm']);prefix.append(ktrue)
            alive=edges[edges[:,2]>0,:2]
            faces=np.ascontiguousarray(FACES[np.isin(EDGES,alive.min(1)*336+alive.max(1)).all(1)])
            for v,p in zip(c.VIEWS,('','hd_')):
                rgb,z,intr=read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                sl,k=native_crop(intr);raw=a[p+'depth'][sl]
                lab=targets[v](a,p)
                mask=lab['mask'];cam=(a['label_nodes'].reshape(-1,3)-a[p+'cam_t'])@a[p+'cam_R']
                q=1/cam[:,2];uv=k[2:]-k[:2]*cam[:,:2]*q[:,None];sheet=np.full(raw.shape,np.inf)
                kernel()(np.ascontiguousarray(np.c_[uv,q]),faces,len(faces),raw.shape[1],raw.shape[0],0.,sheet)
                mask[np.isfinite(sheet)&(raw>0)&(raw<sheet-.003)]=5
                rz=jaws[v].render(*pose(a,p),k)
                mask[np.isfinite(rz)&(raw>0)&(np.abs(raw-rz)<=.0005)]=4
                xy=lab['xy'].reshape(14,2,2)[ROWS].reshape(12,2)
                vis=lab['anchor_ok'].reshape(14,2)[ROWS].ravel()
                vals=dict(rgb=rgb[sl],z=z[sl],k=k,mask=mask,xy=np.vstack((lab['points'],xy)),
                    ok=np.r_[lab['point_ok'],vis],loc=np.isin(mask,[1,2,3]).reshape(len(mask)//8,8,-1,8).any((1,3)))
                for n,x in vals.items():arrays[v][n].append(x.copy())
    roles=[r['role'] for r in m['frames']];assert roles.count('loaded_ref')==roles.count('review_closed_ref')==1
    rec=dict(index=e['index'],seed=e['seed'],band=e['guide_band_m'],scenario=e['scenario'],roles=roles,
        prefix=prefix,manifest_sha256=h,views={})
    for v in c.VIEWS:
        name=f"ep{e['index']:05d}_{v}.npz";path=c.CACHE/name
        with path.open('xb') as out:np.savez(out,**{n:np.stack(x) for n,x in arrays[v].items()})
        rec['views'][v]=dict(name=name,sha256=c.sha(path))
    return rec


def worker(pair):return encode(*pair)


def main():
    g=c.start('cache');tasks=list(c.io.episodes(g,'D2_train'))
    stamp=c.OUT/'cache_world_b_started.json'
    c.put(stamp,dict(protocol=c.sha(c.PROTO),source=c.sha(Path(__file__)),
        previous_attempt=c.sha(c.OUT/'cache_started.json') if (c.OUT/'cache_started.json').exists() else None,
        correction='Legacy GroundTruth.cut_length is not the World B structural endpoint. No train cache files written or weights fit in the aborted attempt. Use canonical DamageBaseline.prefix_rows.'))
    rows=[]
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for r in pool.map(worker,tasks):
            rows.append(r)
            if len(rows)%20==0:print('cached',len(rows),flush=True)
    groups=defaultdict(list)
    for r in rows:groups[r['band'],r['scenario']].append(r['index'])
    for ids in groups.values():
        assert len(ids)==8
        for i,n in enumerate(sorted(ids)):rows[n]['fold']=i%4
    assert len(rows)==160 and sum(len(r['roles']) for r in rows)==2797
    assert all(sum(r['fold']==f and r['band']==b for r in rows)==10 for f in range(4) for b in c.BANDS)
    c.put(c.OUT/'train_cache.json',dict(rows=rows,registration=c.sha(stamp)))


if __name__=='__main__':main()
