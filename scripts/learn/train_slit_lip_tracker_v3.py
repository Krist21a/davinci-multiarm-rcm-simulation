"""Complete four-domain D_train fit for the signed six-class work-corridor candidate."""
import argparse
from collections import Counter
import time

import numpy as np
import torch

import cache_s1b_v3 as cache
import stage1_amendment_io as io
from stage1_amendment_io import data
from slit_lip_track_net_v3 import SEMANTIC_WEIGHTS, STATIONS_V3, TrackerV3, losses
from train_slit_lip_tracker_v2 import channels

RUN = io.ROOT/'s1b_dev_v3'
EPOCHS,BATCH,SEED = 6,4,303
WEIGHTS = dict(mask=1.,heat=2.,visibility=.25,track=.2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train',),default='D_train')
    io.bind(p.parse_args().split)
    eps = data.split_manifest('D_train')
    storage = eps[0]['folder'].parents[2]
    manifest = io.read(cache.ROOT/'cache.json')
    io.verify_sources(io.read(data.checked(cache.ROOT/'registration.json',manifest['registration_sha256'])))
    files = {}
    for r in manifest['receipts']:
        i,v = r['index'],r['view']
        if (not 0<=i<320 or v not in data.VIEWS or (i,v) in files or r['file']!=f'ep{i:05d}_{v}.npz' or
                r['source_frames_sha256']!=io.fingerprint(eps[i]['frames'][eps[i]['reference']:])):
            raise ValueError('foreign cached training data')
        files[i,v] = data.checked(storage/'_cache_s1b_v3'/r['file'],r['sha256'])
    if len(files)!=640:
        raise ValueError('incomplete cache')
    store = storage/'_s1b_dev_v3'
    RUN.mkdir(exist_ok=False)
    store.mkdir(exist_ok=False)
    reg = RUN/'registration.json'
    io.write(reg,dict(amendment_sha256=io.SIGNED,parent_sha256=io.PARENT,seed=SEED,split='D_train',epochs=EPOCHS,
           batch=BATCH,station_ids=STATIONS_V3,anchor_cols=[9,14],class_weights=SEMANTIC_WEIGHTS,
           cache_sha256=data.sha(cache.ROOT/'cache.json'),optimizer='AdamW lr=.0003 decay=.01 grad-clip=1',
           objective=WEIGHTS,negative_preflight='152/152 intact sheet exposures per domain; both direct aperture '
           'and any finite length must have zero false positives. Pre-reference self-pairs. No tuning.',
           calibration='D_cal only after negative preflight; v1 episode maximum residual and strict k<n. '
           'G5 main cohort successive closed, stationary TCP excluding reference; also report all closed poses. '
           'Median and mean absolute error of reference-current bilateral chord versus scorer nodes, per observed station.',
           source_sha256=io.sources('train_slit_lip_tracker_v3.py','calibrate_conformal_stage1_v3.py',
           'slit_lip_track_net_v3.py','s1b_reader_v3.py','stage1_amendment_io.py','s1b_station_context_v2.py',
           'slit_lip_track_net_v2.py','slit_lip_track_net.py','stage1_diag_v2_optics.py','markerless_stage1_data.py',
           'calibrate_conformal_stage1_v2.py','calibrate_conformal_stage1.py','render_twin_unprinted.py')))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    model = TrackerV3().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    history = []
    start = time.monotonic()
    items = list(files)
    for number in range(1,EPOCHS+1):
        stats,counts = {},Counter()
        for j in rng.permutation(len(items)):
            i,v = items[j]
            with np.load(files[i,v],allow_pickle=False) as a:
                vs = {k:torch.from_numpy(a[k]).cuda() for k in a.files}
            for stream in rng.permutation(data.STREAMS):
                key = v+'_'+stream
                z = vs['depth']
                img = channels(vs['rgb'],z if stream=='stream_rgbd' else torch.zeros_like(z))
                for ids in np.array_split(rng.permutation(len(z)),(len(z)+BATCH-1)//BATCH):
                    b = torch.tensor(ids,device='cuda')
                    t = {k:vs[k][b] for k in ('mask','points','point_ok','anchor_ok')}
                    t.update(to_xy=vs['xy'][b],from_xy=vs['xy'][:1].expand(len(b),-1,-1),
                             track_ok=vs['anchor_ok'][b]&vs['anchor_ok'][:1])
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred = model(img[:1].expand(len(b),-1,-1,-1),img[b],vs['k'][b])
                    ls = losses(pred,t)
                    sum(WEIGHTS[k]*x for k,x in ls.items()).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    stats.setdefault(key,Counter()).update({k:x.detach().item()*len(b) for k,x in ls.items()})
                    counts[key] += len(b)
        if len(counts)!=4 or set(counts.values())!={3601}:
            raise ValueError('incomplete four-domain epoch')
        file = store/f'epoch_{number:02d}.pt'
        with file.open('xb') as f:
            torch.save(dict(model=model.state_dict(),epoch=number,registration_sha256=data.sha(reg)),f)
        rec = dict(epoch=number,counts=dict(counts),losses={d:{k:x/counts[d] for k,x in ls.items()} for d,ls in stats.items()},
                   checkpoint=file.as_posix(),sha256=data.sha(file))
        io.write(RUN/f'epoch_{number:02d}.json',rec)
        history.append(rec)
        print(f'{number}/{EPOCHS} full epochs, {counts}',flush=True)
    io.write(RUN/'fit.json',dict(complete=True,registration_sha256=data.sha(reg),epochs=history,
                                  wall_s=time.monotonic()-start))


if __name__=='__main__':
    main()
