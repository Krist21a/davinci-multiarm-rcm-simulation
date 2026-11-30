"""Write-once six-station D_train cache. Reference and label geometry never enter the optical inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from markerless_stage1_supervision import sheet_targets
from markerless_stage1_supervision_v3 import intact_mask
from stage1_amendment_io import ROOT, data, read, write
import stage1_amendment_io as io

RUN = ROOT/'s1b_dev_v4'
STORAGE = Path(read(data.PROTOCOL_PATH)['splits_and_budget']['storage']['root'])
CACHE = STORAGE/'_cache_s1b_v4'
STATIONS_V4 = (0,2,4,6,8,10)
HOLD = frozenset((0,1,2,3,4,5,6,7,8,10,12,13,14,15,16,18))
FIT = frozenset(range(320))-HOLD
OLD = ROOT/'s1b_cache_v3/cache.json'
OLD_SHA = 'b6446a29959faa71ec194786184e3931bdc2c5dcdf4c5421a9e0907e8d65c78f'
CAL_SHA = '899c5ba3ad8abca36ae2a403169ffd63ee65a5e1428af52634947cf578ff7097'
VAL_SHA = 'b08ce2ed8bb0cd41aa2d330b7643f480da4db4e1fd70594a219bd61ce74f0cac'
PROTOCOLS = {v:h for v,h in zip(('v1','v1_1','v1_2','v1_3','v1_3_1'),(io.PARENT,io.SIGNED,
    'a42b87c179ac7181b66b8dba1887591974e8ce53b26b5b4b8a9534ff0283439e',
    '993b56aaa1f2d8f6a03490cef737e5fec543d2ddff7bd5e7e68a4789945cd6df',
    'bdb3d8d8da848d8eecd6d9785c1ed7c254fd622cb5d5eddf5ef43a75533f33f4'),strict=True)}
RULES = dict(negative='All 271 exposures tested; sheetless frames reported separately. In every domain zero '
    'aperture_supported and zero finite estimates on all uncut frames including pre-I0 self-pairs.',
    preflight='Versus the frozen v3.1 on exactly the same 16 trajectories (v3.1 trained on them): no fewer '
    'effective trajectories or worse trajectory-max p50 in any domain. Main RGB-D must gain >=2 effective '
    'trajectories (up to all 16), reach >=12/16 and lower trajectory-max p50 by >=10%. Both RGB-D hold '
    'medians <0.25 mm with nonempty support. No tuning after results.',
    calibration='One 40-trajectory D_cal evaluation, v1.2 exact k<=n. All four calibrated with zero '
    'uncut aperture/length false positives, n>=v3.1 and radius strictly smaller than v3.1, Main RGB-D '
    'n>=30; both stereo hold medians <0.25mm. Failure in any domain stops all subsequent evaluation.',
    validation='Once, only after calibration qualifies. Reference the pinned v4.2 tool validation without running '
    'the tool. G3-G6 unchanged. D_val is a reused development validation, not a fresh blind test. No H1.')


def guard(split,training=False):
    if split not in ('D_train','D_cal','D_val'):
        raise PermissionError('development splits only')
    denied = {'d_train','d_cal','d_val'}-{split.lower()}
    def check(event,args):
        if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes)):
            return
        parts = Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).parts
        if any(s.lower() in denied or 'h1_holdout' in s.lower() for s in parts):
            raise PermissionError('locked split')
        if training:
            for s in parts:
                tag = s.lower().split('_')[0].split('.')[0]
                if len(tag)==7 and tag.startswith('ep') and tag[2:].isdigit() and int(tag[2:]) not in FIT:
                    raise PermissionError('holdout may not be opened during fit')
    sys.addaudithook(check)


def verify():
    for v,h in PROTOCOLS.items():
        data.checked(data.PROTOCOL_PATH.with_name(f'markerless_stage1_{v}.json'),h)
    data.checked(ROOT/'stage1_eval_dval_v1/evaluation.json',VAL_SHA)
    data.checked(ROOT/'s1b_calibration_v3_1/calibration.json',CAL_SHA)
    a = read(data.checked(ROOT/'s1_diag_v2/registration.json','3ea06f2b8a65bb4d10b7740bbfbafed2672b646f12f12ec7c9d21cfe35b4afff'))
    b = read(data.checked(ROOT/'s1c_replay_v1/replay.json','e8830ecf4a6ef69ca8e57a2d5ad92ed1ebc99007af3b4f85865f657becb40e62'))
    if set(a['indices'])!=HOLD or set(map(int,b['verified']))!=HOLD:
        raise ValueError('historical trajectory identity mismatch')


def labels(x):
    xy = x['xy'].reshape(14,2,2)[list(STATIONS_V4)].reshape(12,2)
    ok = x['anchor_ok'].reshape(14,2)[list(STATIONS_V4)].ravel()
    return dict(mask=x['mask'],xy=np.vstack((x['points'],xy)),ok=np.r_[x['point_ok'],ok])


def worker(job):
    ep,receipts = job
    i,ref,rs = ep['index'],ep['reference'],ep['frames']
    if ep['split']!='D_train' or ep['folder'].parents[2]!=STORAGE:
        raise ValueError('cache outside D_train')
    out = []
    cad = io.cutter(STORAGE)
    for v,p in zip(data.VIEWS,('','hd_')):
        name = f'ep{i:05d}_{v}.npz'
        prior = receipts[v]
        if (prior['source_frames_sha256']!=io.fingerprint(rs[ref:]) or prior['file']!=name
                or prior['index']!=i or prior['view']!=v):
            raise ValueError('v3 six-class cache identity')
        records = []
        for r in rs[:ref]:
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                rgb,z,k = io.decoded(a,r,v)
                x = sheet_targets(a,p,cad)
                x['mask'] = intact_mask(a,p,x['mask'])
                records.append(dict(rgb=rgb,z=z,k=k,**labels(x)))
        with np.load(data.checked(STORAGE/'_cache_s1b_v3'/name,prior['sha256']),allow_pickle=False) as zf:
            a = {k:zf[k] for k in zf.files}
            if len(a['rgb'])!=len(rs)-ref:
                raise ValueError('incomplete paired cache')
            for j in range(len(a['rgb'])):
                records.append(dict(rgb=a['rgb'][j],z=a['depth'][j],k=a['k'][j],
                                    **labels({k:a[k][j] for k in ('mask','xy','anchor_ok','points','point_ok')})))
        with (CACHE/name).open('xb') as f:
            np.savez(f,**{k:np.stack([r[k] for r in records]) for k in records[0]},ref=np.int64(ref))
        out.append(dict(index=i,view=v,file=name,sha256=data.sha(CACHE/name),frames=len(rs),ref=ref,
                        role='fit' if i in FIT else 'held_out',frame_sha256=io.fingerprint(rs)))
    return out


def main():
    guard('D_train')
    verify()
    eps = data.split_manifest('D_train')
    if sum(len(e['frames']) for e in eps if e['index'] in HOLD)!=271:
        raise ValueError('wrong replay length')
    archive = read(data.checked(OLD,OLD_SHA))
    old = {(r['index'],r['view']):r for r in archive['receipts']}
    if len(old)!=640 or RUN.exists() or CACHE.exists():
        raise ValueError('missing parent or study already reserved')
    RUN.mkdir()
    CACHE.mkdir()
    reg = RUN/'cache_registration.json'
    write(reg,dict(protocols=PROTOCOLS,study='Independent user-requested S1-B six-station candidate; not the '
        'historical conditional row-12 v4 experiment.',previous_validation_sha256=VAL_SHA,legacy_calibration_sha256=CAL_SHA,
        sources=io.sources('cache_s1b_v4.py','markerless_stage1_supervision.py','markerless_stage1_supervision_v3.py'),
        fit=sorted(FIT),held_out=sorted(HOLD),parent_cache_sha256=OLD_SHA,stations=STATIONS_V4,bank_columns=[9,14],
        six_classes=True,frame_scope='Every D_train frame. Self-reference up to I0, immutable I0 thereafter.',
        epochs_per_view=18,release_criteria=RULES))
    records = []
    with ProcessPoolExecutor(max_workers=3,initializer=guard,initargs=('D_train',)) as pool:
        for j,result in enumerate(pool.map(worker,[(e,{v:old[e['index'],v] for v in data.VIEWS}) for e in eps]),1):
            records.extend(result)
            if j%40==0:
                print('cached',j,flush=True)
    write(RUN/'cache.json',dict(registration_sha256=data.sha(reg),receipts=records))


if __name__=='__main__':
    main()
