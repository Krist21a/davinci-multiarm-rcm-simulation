"""Fixed-final, separate cameras. The fit process cannot open even one held-out sensor file."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
import torch

from cache_s1c_v4_1 import CACHE, EPISODES, MANIFEST, RUN, SIGNED, TRAIN, bind, data, io, require_oracle
from detector_v4_1 import DetectorV4, objective

REG = RUN/'training_registration.json'
EPOCHS = 20
BATCH = 8


def fit_guard(event,args):
    if event not in ('open','os.scandir','os.listdir') or not isinstance(args[0],(str,bytes)):
        return
    parts = Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).parts
    for part in parts:
        tag = part.lower().split('.')[0].split('_')[0]
        if len(tag)==7 and tag.startswith('ep') and tag[2:].isdigit() and int(tag[2:]) not in TRAIN:
            raise PermissionError('held-out episode cannot enter the fit process')


def files_for_fit(receipts,view):
    files = {}
    for r in receipts:
        i = r['index']
        if r['view']!=view or i not in TRAIN:
            continue
        if i in files or r['file']!=f'ep{i:05d}_{view}.npz' or r['role']!='fit':
            raise ValueError('foreign fit receipt')
        files[i] = data.checked(CACHE/r['file'],r['sha256'])
    if set(files)!=TRAIN:
        raise ValueError('incomplete fit split')
    return files


def epoch(model,opt,files,rng):
    total,seen,losses = 0,set(),[]
    for keys in np.array_split(rng.permutation(sorted(files)),38):
        arrays = {k:[] for k in ('rgb','z','visible','amodal','xy','ok')}
        for i in keys:
            if i in seen or i not in TRAIN:
                raise ValueError('duplicate/held-out fit example')
            seen.add(i)
            with np.load(files[i],allow_pickle=False) as f:
                for k in arrays:
                    arrays[k].append(f[k])
        rgb,z,v,a,xy,ok = [torch.from_numpy(np.concatenate(q)) for q in arrays.values()]
        for ids in np.array_split(rng.permutation(len(z)),(len(z)+BATCH-1)//BATCH):
            rgbd = rgb[ids].cuda().permute(0,3,1,2).float()/255
            depth = z[ids,None].cuda().float()*4
            paired = torch.cat((torch.cat((rgbd,depth),1),torch.cat((rgbd,torch.zeros_like(depth)),1)))
            masks = torch.stack((v[ids],a[ids]),1).cuda().repeat(2,1,1,1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out = model(paired.contiguous(memory_format=torch.channels_last))
                loss = objective(out,xy[ids].cuda().repeat(2,1,1),ok[ids].cuda().repeat(2,1),masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach()*len(ids))
            total += len(ids)
    if seen!=TRAIN or total!=5015:
        raise ValueError('incomplete full paired epoch')
    return total,float(torch.stack(losses).sum()/total)


def main():
    bind()
    sys.addaudithook(fit_guard)
    require_oracle()
    cache = io.read(MANIFEST)
    cache_reg = io.read(data.checked(RUN/'cache_registration.json',cache['registration_sha256']))
    if cache_reg['amendment_sha256']!=SIGNED or set(cache_reg['train'])!=TRAIN or len(cache['receipts'])!=640:
        raise ValueError('bad cache binding')
    for k,h in cache_reg['source_sha256'].items():
        data.checked(io.HERE/k,h)
    files = {v:files_for_fit(cache['receipts'],v) for v in data.VIEWS}
    io.write(REG,dict(amendment_sha256=SIGNED,cache_sha256=data.sha(MANIFEST),criteria_sha256=data.sha(RUN/'release_criteria.json'),
        train=sorted(TRAIN),held_out=sorted(EPISODES),epochs=EPOCHS,seed=731,batch_per_stream=BATCH,
        native_field=384,local_tile=dict(main=96,hd=128),localizer='Optical 48x48 coarse head only; same learned '
        'localization in fit and inference. No teacher-forced crop, pose, prior or label channel. '
        'CAD amodal occupancy auxiliary loss, full native local dual masks and 32 native heatmaps. '
        'Every fit exposure including negatives appears in both streams every epoch. Fixed final epoch.',
        optimizer='AdamW lr=0.0006, clip=2, cosine eta_min=0.000015',sigma_heatmap_px=1.5,
        source_sha256=io.sources('detector_v4_1.py','train_s1c_detector_v4_1.py','cache_s1c_v4_1.py')))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    weights = {}
    for vi,view in enumerate(data.VIEWS):
        torch.manual_seed(731+vi)
        rng = np.random.default_rng(731+vi)
        model = DetectorV4(view).cuda().to(memory_format=torch.channels_last).train()
        opt = torch.optim.AdamW(model.parameters(),lr=.0006,fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.000015)
        for ep in range(1,EPOCHS+1):
            start = time.monotonic()
            n,loss = epoch(model,opt,files[view],rng)
            log = dict(view=view,epoch=ep,n_per_stream=n,loss=loss,lr=opt.param_groups[0]['lr'],seconds=time.monotonic()-start)
            io.write(RUN/f'{view}_epoch_{ep:02d}.json',log)
            print(log,flush=True)
            sched.step()
        path = RUN/f'detector_v4_{view}.pt'
        with path.open('xb') as f:
            torch.save(dict(model=model.state_dict(),view=view,epochs=EPOCHS,registration_sha256=data.sha(REG)),f)
        weights[view] = data.sha(path)
    io.write(RUN/'fit.json',dict(registration_sha256=data.sha(REG),weights=weights,epochs=EPOCHS,
                     fit_episodes=304,held_out_gradient_exposures=0,samples_per_domain_per_epoch=5015))


if __name__=='__main__':
    main()
