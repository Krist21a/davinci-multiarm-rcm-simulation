"""First offline S1-B development fit; only the audited D_train cohort reaches the optimizer."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import markerless_stage1_data as data
from markerless_stage1_supervision import sheet_targets
from slit_lip_track_net import SlitLipTrackNet, losses

SEED = 101
EPOCHS = 4
BATCH = 2
LR = .0003
WEIGHTS = dict(mask=3.,heat=.15,visibility=.025,track=1.)
DOMAINS = tuple((view,stream) for view in data.VIEWS for stream in data.STREAMS)
RUN = data.ROOT.parent/'s1b_dev_v1'
CAD_SHA = '6b6a86a3f55d1d2761ed19c25b5b7f90d7887bb441c6a7788a2aa5dd21c8f031'


def write(path, obj):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def read_episode(ep, view, stream, cutter):
    if ep['split']!='D_train':
        raise ValueError('gradient input must be D_train')
    prefix = 'hd_' if view=='hd' else ''
    frames = ep['frames'][ep['reference']:]
    ref = None
    rows = []
    for row in frames:
        with np.load(data.checked(ep['folder']/row['name'],row['sha256']),allow_pickle=False) as a:
            rgb,depth,k,_ = data.sensor_crop(a,row,view,stream)
            image = data.image_channels(rgb,depth).astype(np.float16)
            target = sheet_targets(a,prefix,cutter)
            if ref is None:
                ref = image,target
            targets = {key:target[key] for key in ('mask','points','point_ok')}
            targets.update(from_xy=ref[1]['xy'],to_xy=target['xy'],
                           track_ok=ref[1]['anchor_ok']&target['anchor_ok'])
            rows.append((image,k,targets))
    return ref[0],rows


def episodes(pool, plan):
    pending = deque()
    source = iter(plan)
    for _ in range(3):
        item = next(source,None)
        if item:
            pending.append(pool.submit(read_episode,*item))
    while pending:
        result = pending.popleft().result()
        item = next(source,None)
        if item:
            pending.append(pool.submit(read_episode,*item))
        yield result


def fit(out, smoke):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('registered CUDA BF16 environment not available')
    all_episodes = data.split_manifest('D_train')
    selected = all_episodes[:4] if smoke else all_episodes
    epochs = 1 if smoke else EPOCHS
    raw_root = selected[0]['folder'].parents[2]
    store = raw_root/('_s1b_smoke_v1' if smoke else '_s1b_dev_v1')
    with np.load(data.checked(raw_root/'s1_stage1_cad_v1.npz',CAD_SHA),allow_pickle=False) as a:
        cutter = {key[7:]:a[key] for key in a.files if key.startswith('420179_')}
    out.mkdir(exist_ok=False)
    store.mkdir(exist_ok=False)
    here = Path(__file__).resolve().parent
    source = {n:data.sha(here/n) for n in (
        Path(__file__).name,'slit_lip_track_net.py','markerless_stage1_data.py',
        'markerless_stage1_supervision.py','build_visible_slit_labels.py','render_twin_unprinted.py',
        'export_markerless_stage1_cad.py')}
    write(out/'registration.json',dict(
        scope='Infrastructure smoke only' if smoke else 'First S1-B representation fit; not a gate or stop permit',
        development_audit_sha256=data.AUDIT_SHA256,source_sha256=source,optimizer='AdamW',
        seed=SEED,epochs=epochs,batch=BATCH,lr=LR,loss_weights=WEIGHTS,grad_norm_limit=1.,
        domains=DOMAINS,order='Fixed permutation per epoch, each episode rotates through one of four domains',
        frame_use='Loaded reference and every subsequent exposure; no filter by DONE/FAILED',
        input_fields=['I_0 (RGB or RGB-D)','I_t (RGB or RGB-D)','K'],
        target_labels='Depth-corroborated mesh weak aperture, banks, cutter jaws and sparse visibility landmarks. '
                      'No labels for unobserved pixels or retractor identity. No dense lip-curve supervision.',
        dvrk_geometry_sha256=CAD_SHA,
        selected_episodes=[e['index'] for e in selected],torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(),output_root=store.as_posix()))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device('cuda')
    net = SlitLipTrackNet().to(device)
    optim = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01)
    gen = np.random.default_rng(SEED)
    history = []
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for epoch in range(epochs):
                order = gen.permutation(len(selected))
                requests = [(selected[i],*DOMAINS[(selected[i]['index']+epoch)%len(DOMAINS)],cutter) for i in order]
                net.train()
                tally,classes = Counter(),Counter()
                updates = n_frames = 0
                for n,(reference,rows) in enumerate(episodes(pool,requests),1):
                    ref = torch.from_numpy(reference).to(device,dtype=torch.float32)[None]
                    for i in range(0,len(rows),BATCH):
                        items = rows[i:i+BATCH]
                        cur = torch.from_numpy(np.stack([x[0] for x in items])).to(device,dtype=torch.float32)
                        k = torch.from_numpy(np.stack([x[1] for x in items])).to(device)
                        target = {key:torch.from_numpy(np.stack([x[2][key] for x in items])).to(device)
                                  for key in items[0][2]}
                        for mask in (x[2]['mask'] for x in items):
                            classes.update(dict(enumerate(np.bincount(mask.ravel(),minlength=256).tolist())))
                        optim.zero_grad(set_to_none=True)
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            pred = net(ref.expand(len(items),-1,-1,-1),cur,k)
                        ts = losses(pred,target)
                        loss = sum(WEIGHTS[key]*v for key,v in ts.items())
                        if not torch.isfinite(loss):
                            raise ValueError('nonfinite loss')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                        optim.step()
                        tally.update({key:float(v.detach()) for key,v in ts.items()})
                        n_frames += len(items)
                        updates += 1
                    if n%20==0 or n==len(requests):
                        print(f'epoch {epoch+1}/{epochs} {n}/{len(requests)} episodes, {n_frames} pairs',flush=True)
                path = store/f'epoch_{epoch+1:02d}.pt'
                with path.open('xb') as f:
                    torch.save(dict(model=net.state_dict(),epoch=epoch+1,
                                    registration_sha256=data.sha(out/'registration.json')),f)
                row = dict(epoch=epoch+1,updates=updates,pairs=n_frames,
                           mean_train_losses={k:v/updates for k,v in tally.items()},
                           weak_class_pixels={k:classes[k] for k in (0,1,2,3,4,255)},
                           checkpoint=path.as_posix(),sha256=data.sha(path))
                write(out/f'epoch_{epoch+1:02d}.json',row)
                history.append(row)
        write(out/'fit.json',dict(complete=True,epochs=history,wall_s=time.monotonic()-started,
                                  protocol_acceptance=False))
    except Exception as exc:
        write(out/'fit_error.json',dict(complete=False,epochs=history,error=f'{type(exc).__name__}: {exc}',
                                        wall_s=time.monotonic()-started))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',default='D_train')
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    if a.split!='D_train':
        p.error('training only supports D_train; H1 remains locked')
    fit(RUN.with_name('s1b_smoke_v1') if a.smoke else RUN,a.smoke)


if __name__=='__main__':
    main()
