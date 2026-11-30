"""Manifest-bound Stage 1 development frames and an explicit sensor-input boundary."""
import hashlib
import json
from pathlib import Path

import numpy as np

from render_twin_unprinted import PROTOCOL_PATH, REPO, load_registered_protocol, make_stream_rgbd

ROOT = REPO/'validation/task/markerless_stage1_v1/development_v2_continued'
AUDIT_SHA256 = 'c156b8c7a76e9485b85b35c654092bf5006e76af23c4ff144e9e1e6a2b98a8c4'
COUNTS = {'D_train':320,'D_cal':40,'D_val':40}
STREAMS = ('stream_rgbd','stream_rgb_fk')
VIEWS = ('main','hd')
SIZE = 384


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(path, digest):
    path = Path(path)
    if sha(path)!=digest:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path


def split_manifest(split):
    # Check before resolving any storage path or episode seed.
    if split not in COUNTS:
        raise ValueError('only D_train/D_cal/D_val are available; H1 is hard-locked')
    proto = load_registered_protocol()
    audit = json.loads(checked(ROOT/'audit_v2.json',AUDIT_SHA256).read_bytes())
    if not audit['passed'] or audit['episodes']!=400 or not all(audit['gates'].values()):
        raise ValueError('unqualified development data')
    capture = json.loads(checked(ROOT/'capture.json',audit['capture_sha256']).read_bytes())
    reg = json.loads(checked(ROOT/'registration.json',audit['registration_sha256']).read_bytes())
    version = reg['raw_version']
    storage = Path(proto['splits_and_budget']['storage']['root'])
    if (reg['protocol_sha256']!=sha(PROTOCOL_PATH) or reg['storage']!=storage.as_posix()
            or version!='markerless_v2_continued' or capture['registration_sha256']!=audit['registration_sha256']):
        raise ValueError('unexpected data version')
    result = []
    for n in range(COUNTS[split]):
        name = f'{split}/ep{n:05d}.json'
        rec = json.loads(checked(ROOT/name,capture['outcomes'][name]['manifest_sha256']).read_bytes())
        folder = storage/split/f'ep{n:05d}'/version
        if (rec['episode']['split'],rec['episode']['index'])!=(split,n) or Path(rec['out']).resolve()!=folder.resolve():
            raise ValueError(f'split/path mismatch: {name}')
        frames = rec['frames']
        base = next((i for i,r in enumerate(frames) if r['name']==rec['reference_frame']),None)
        if base is None:
            raise ValueError(f'unpaired episode: {name}')
        result.append(dict(index=n,split=split,folder=folder,frames=frames,reference=base,
                           guide_band_m=rec['episode']['guide_band_m'],state=rec['final_state']))
    return result


def native_crop(intr):
    w,h,f,far = map(float,intr)
    if (w,h) not in ((640.,480.),(1280.,960.)) or min(f,far)<=0:
        raise ValueError('unregistered camera')
    x,y = (int(w)-SIZE)//2,(int(h)-SIZE)//2
    return np.s_[y:y+SIZE,x:x+SIZE],np.array([f,f,w/2-x-.5,h/2-y-.5],dtype=np.float32)


def sensor_crop(a, row, view, stream, *, tool_prior=False):
    """Return only image channels and K, plus optional corrupted pose/jaw for S1-C."""
    if view not in VIEWS or stream not in STREAMS:
        raise ValueError('unknown view or stream')
    prefix = 'hd_' if view=='hd' else ''
    intr = a[prefix+'intrinsics']
    crop,k = native_crop(intr)
    rgb = a[prefix+'rgb']
    if stream=='stream_rgbd':
        _,d,_ = make_stream_rgbd(rgb,a[prefix+'depth'],intr,row['sigma_m'],row['rgbd_seed'])
        depth = np.array(d[crop],dtype=np.float32,copy=True)
        prior = None
    else:
        depth = None
        prior = (a['sensor_fk_tcp_M'],float(a['sensor_fk_jaw_rad'])) if tool_prior else None
    return np.array(rgb[crop],copy=True),depth,k,prior


def image_channels(rgb, depth):
    """Use one shared RGB backbone; the fourth channel is zero for monocular RGB."""
    z = np.zeros(rgb.shape[:2],np.float32) if depth is None else depth
    return np.concatenate((rgb.transpose(2,0,1).astype(np.float32)/255,z[None]*4),axis=0)
