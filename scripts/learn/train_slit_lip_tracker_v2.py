"""Six full passes over every training pair in each of the four registered domains."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cache_s1b_v2 as cache
import markerless_stage1_data as data
from slit_lip_track_net_v2 import STATIONS, losses
from s1b_station_context_v2 import StationTracker

RUN = data.ROOT.parent/'s1b_dev_v2'
EPOCHS,BATCH,SEED = 6,4,202
LR = .0003
WEIGHTS = dict(mask=1.,heat=2.,visibility=.25,track=.2)


def verified_index(episodes):
    reg = json.loads((cache.ROOT/'registration.json').read_bytes())
    index = json.loads((cache.ROOT/'cache.json').read_bytes())
    if (index['registration_sha256']!=data.sha(cache.ROOT/'registration.json') or reg['split']!='D_train'
            or reg['diagnostic_sha256']!=cache.DIAG_SHA or reg['audit_sha256']!=data.AUDIT_SHA256):
        raise ValueError('unqualified cache')
    for name,h in reg['sha256'].items():
        data.checked(cache.HERE/name,h)
    root = cache.train_cache_root(episodes)
    files = {}
    for r in index['receipts']:
        i,view = r['index'],r['view']
        if i not in range(len(episodes)) or view not in data.VIEWS or (i,view) in files:
            raise ValueError('duplicate or foreign training data')
        ep = episodes[i]
        rows = ep['frames'][ep['reference']:]
        if (len(rows)!=r['frames'] or r['file']!=f'ep{i:05d}_{view}.npz' or
                hashlib.sha256(''.join(x['sha256'] for x in rows).encode()).hexdigest()!=r['source_frames_sha256']):
            raise ValueError('cache sample mismatch')
        files[i,view] = data.checked(root/r['file'],r['sha256'])
    if len(files)!=640:
        raise ValueError('incomplete training cache')
    return files


def channels(rgb,depth):
    return torch.cat((rgb.permute(0,3,1,2)/255.,depth[:,None]*4),1)


def epoch(model,opt,files,rng):
    # Adjacent RGB/RGB-D passes reuse the decoded arrays, not TCP, poses or metadata.
    all_counts,all_losses,all_updates = Counter(),{},Counter()
    items = list(files)
    for n,idx in enumerate(rng.permutation(len(items)),1):
        i,view = items[idx]
        with np.load(files[i,view],allow_pickle=False) as a:
            values = {k:torch.from_numpy(a[k]).cuda() for k in a.files}
        for stream in rng.permutation(data.STREAMS):
            key = view+'_'+stream
            if key not in all_losses:
                all_losses[key] = Counter()
            z = values['depth']
            img = channels(values['rgb'],z if stream=='stream_rgbd' else torch.zeros_like(z))
            for ids in np.array_split(rng.permutation(len(img)),(len(img)+BATCH-1)//BATCH):
                batch = torch.tensor(ids,device='cuda')
                size = len(batch)
                t = {k:values[k][batch] for k in ('mask','points','point_ok','anchor_ok')}
                t.update(from_xy=values['xy'][0].expand(size,-1,-1),to_xy=values['xy'][batch],
                         track_ok=t['anchor_ok']&values['anchor_ok'][0])
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred = model(img[:1].expand(size,-1,-1,-1),img[batch],values['k'][batch])
                pieces = losses(pred,t)
                loss = sum(WEIGHTS[k]*v for k,v in pieces.items())
                if not loss.isfinite():
                    raise ValueError('nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                all_losses[key].update({k:float(v.detach())*size for k,v in pieces.items()})
                all_updates[key] += 1
                all_counts[key] += size
        if n%40==0:
            print(f'{n}/{len(items)} episode/views',flush=True)
    return {domain:dict(pairs=count,updates=all_updates[domain],
                        train_losses={k:v/count for k,v in all_losses[domain].items()})
            for domain,count in all_counts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',default='D_train')
    if p.parse_args().split!='D_train':
        p.error('only D_train is allowed')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    episodes = data.split_manifest('D_train')
    expected = sum(len(ep['frames'])-ep['reference'] for ep in episodes)
    files = verified_index(episodes)
    store = cache.train_cache_root(episodes).parent/'_s1b_dev_v2'
    if store.exists() or RUN.exists():
        raise FileExistsError('training output exists')
    RUN.mkdir()
    store.mkdir()
    reg = RUN/'registration.json'
    cache.write(reg,dict(split='D_train',indices=list(range(320)),epochs_per_domain=EPOCHS,batch=BATCH,seed=SEED,
          lr=LR,weights=WEIGHTS,optimizer='AdamW, weight decay .01, grad clip 1',data_audit_sha256=data.AUDIT_SHA256,
          cache_sha256=data.sha(cache.ROOT/'cache.json'),diagnostic_sha256=cache.DIAG_SHA,domain_pairs=expected,
          gaussian_sigma_px=2.,station_ids=STATIONS,streams=data.STREAMS,views=data.VIEWS,
          source_sha256=cache.source_hash(Path(__file__).name,'slit_lip_track_net_v2.py','slit_lip_track_net.py',
               'calibrate_conformal_stage1.py','calibrate_conformal_stage1_v2.py','markerless_stage1_data.py',
               's1b_station_context_v2.py'),
          calibration_source_sha256=data.sha(cache.HERE/'calibrate_conformal_stage1_v2.py'),
          calibration='require identifiable entry side and physically ordered station labels; no extrapolation; '
                      'local valid banks and actual aperture depth required on RGB-D; no new threshold search'))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    net = StationTracker().cuda().train()
    opt = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01)
    history = []
    start = time.monotonic()
    try:
        for number in range(1,EPOCHS+1):
            domains = epoch(net,opt,files,rng)
            if len(domains)!=4 or any(r['pairs']!=expected for r in domains.values()):
                raise ValueError('incomplete domain epoch')
            path = store/f'epoch_{number:02d}.pt'
            with path.open('xb') as f:
                torch.save(dict(registration_sha256=data.sha(reg),model=net.state_dict(),epoch=number),f)
            rec = dict(epoch=number,domains=domains,checkpoint=path.as_posix(),sha256=data.sha(path))
            cache.write(RUN/f'epoch_{number:02d}.json',rec)
            history.append(rec)
            print(f'full epoch {number}/{EPOCHS}: {domains}',flush=True)
        cache.write(RUN/'fit.json',dict(complete=True,epochs=history,wall_s=time.monotonic()-start,
                                        registration_sha256=data.sha(reg)))
    except Exception as exc:
        cache.write(RUN/'fit_error.json',dict(complete=False,error=f'{type(exc).__name__}: {exc}',epochs=history))
        raise


if __name__=='__main__':
    main()
