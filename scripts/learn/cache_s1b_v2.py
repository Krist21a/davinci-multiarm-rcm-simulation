"""Cache each registered training exposure/view once, independently of its two sensor streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

import markerless_stage1_data as data
from markerless_stage1_supervision import sheet_targets

DIAG = data.ROOT.parent/'s1b_diag_v1/diagnostic.json'
DIAG_SHA = '51ca51dc54925845ad7219432cda6b096fd06537dbc36c3fcb923c0f4d43e1f4'
CAD_SHA = '6b6a86a3f55d1d2761ed19c25b5b7f90d7887bb441c6a7788a2aa5dd21c8f031'
ROOT = data.ROOT.parent/'s1b_cache_v2'
HERE = Path(__file__).resolve().parent


def write(path,obj):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def source_hash(*paths):
    return {str(path):data.sha(HERE/path) for path in paths}


def train_cache_root(episodes):
    return episodes[0]['folder'].parents[2]/'_cache_s1b_v2'


def one(ep):
    if ep['split']!='D_train':
        raise ValueError('D_train only')
    root = train_cache_root([ep])
    with np.load(data.checked(root.parent/'s1_stage1_cad_v1.npz',CAD_SHA),allow_pickle=False) as a:
        cutter = {k[7:]:a[k] for k in a.files if k.startswith('420179_')}
    receipts = []
    for view,prefix in zip(data.VIEWS,('','hd_'),strict=True):
        rows = []
        hashes = []
        for rec in ep['frames'][ep['reference']:]:
            path = data.checked(ep['folder']/rec['name'],rec['sha256'])
            with np.load(path,allow_pickle=False) as a:
                rgb,z,k,_ = data.sensor_crop(a,rec,view,'stream_rgbd')
                target = sheet_targets(a,prefix,cutter)
                rows.append(dict(rgb=rgb,depth=z,k=k,**target))
                hashes.append(rec['sha256'])
        cache = root/f"ep{ep['index']:05d}_{view}.npz"
        with cache.open('xb') as f:
            np.savez(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        receipts.append(dict(index=ep['index'],view=view,file=cache.name,frames=len(rows),
                             source_frames_sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
                             sha256=data.sha(cache)))
    return receipts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',default='D_train')
    if p.parse_args().split!='D_train':
        p.error('cache only supports D_train')
    data.checked(DIAG,DIAG_SHA)
    episodes = data.split_manifest('D_train')
    root = train_cache_root(episodes)
    if ROOT.exists() or root.exists():
        raise FileExistsError('preserving existing cache registration or payload')
    ROOT.mkdir()
    root.mkdir()
    write(ROOT/'registration.json',dict(split='D_train',diagnostic_sha256=DIAG_SHA,audit_sha256=data.AUDIT_SHA256,
          frames='All 320 episodes including FAILED, loaded reference through final frame, both cameras.',
          sha256=source_hash('cache_s1b_v2.py','markerless_stage1_data.py','markerless_stage1_supervision.py',
                             'render_twin_unprinted.py','build_visible_slit_labels.py'),cad_sha256=CAD_SHA))
    receipts = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,rows in enumerate(pool.map(one,episodes),1):
            receipts.extend(rows)
            if i%20==0:
                print(f'cached {i}/320',flush=True)
    write(ROOT/'cache.json',dict(registration_sha256=data.sha(ROOT/'registration.json'),receipts=receipts))


if __name__=='__main__':
    main()
