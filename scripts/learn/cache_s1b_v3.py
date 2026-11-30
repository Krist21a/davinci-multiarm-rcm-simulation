"""Versioned D_train cache. Reuse only hash-verified decoded v2 sensors and unchanged label channels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from markerless_stage1_supervision_v3 import intact_mask
import stage1_amendment_io as io
from stage1_amendment_io import data

ROOT = io.ROOT/'s1b_cache_v3'
OLD = io.ROOT/'s1b_cache_v2/cache.json'
OLD_SHA = '31ff2e477b1a7fca00e8298fe9dfd760eea53a8faf28c9d68dc43b6a3e3abc51'


def worker(item):
    ep,old = item
    if ep['split']!='D_train':
        raise ValueError('train-only cache')
    storage = ep['folder'].parents[2]
    out = []
    frames = ep['frames'][ep['reference']:]
    for prefix,view in zip(('','hd_'),data.VIEWS,strict=True):
        name = f"ep{ep['index']:05d}_{view}.npz"
        receipt = old[view]
        if receipt['source_frames_sha256']!=io.fingerprint(frames) or receipt['file']!=name:
            raise ValueError('cache is not paired with raw training frames')
        with np.load(data.checked(storage/'_cache_s1b_v2'/name,receipt['sha256']),allow_pickle=False) as a:
            payload = {k:a[k] for k in a.files}
        for j,r in enumerate(frames):
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                payload['mask'][j] = intact_mask(a,prefix,payload['mask'][j])
        file = storage/'_cache_s1b_v3'/name
        with file.open('xb') as f:
            np.savez(f,**payload)
        out.append(dict(index=ep['index'],view=view,file=name,sha256=data.sha(file),frames=len(frames),
                        intact_px=int((payload['mask']==5).sum()),source_frames_sha256=receipt['source_frames_sha256']))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train',),default='D_train')
    io.bind(p.parse_args().split)
    eps = data.split_manifest('D_train')
    storage = eps[0]['folder'].parents[2]
    old = json.loads(data.checked(OLD,OLD_SHA).read_bytes())['receipts']
    idx = {(r['index'],r['view']):r for r in old}
    ROOT.mkdir(exist_ok=False)
    (storage/'_cache_s1b_v3').mkdir(exist_ok=False)
    io.write(ROOT/'registration.json',dict(amendment_sha256=io.SIGNED,parent_sha256=io.PARENT,split='D_train',
             old_cache_sha256=OLD_SHA,source_sha256=io.sources('cache_s1b_v3.py','markerless_stage1_supervision_v3.py',
             'stage1_amendment_io.py','markerless_stage1_supervision.py'),intact_seam=5))
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,r in enumerate(pool.map(worker,[(ep,{v:idx[ep['index'],v] for v in data.VIEWS}) for ep in eps]),1):
            rows.extend(r)
            if i%40==0:
                print(f'cached {i}/320',flush=True)
    if len(rows)!=640 or any(not sum(r['intact_px'] for r in rows if r['view']==v) for v in data.VIEWS):
        raise ValueError('incomplete cache or camera without visible intact seam')
    io.write(ROOT/'cache.json',dict(receipts=rows,registration_sha256=data.sha(ROOT/'registration.json')))


if __name__=='__main__':
    main()
