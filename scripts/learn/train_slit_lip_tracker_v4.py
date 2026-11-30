"""Two fixed-final fits, sharing each view's network across stereo and monocular inputs."""
import time

import numpy as np
import torch

from cache_s1b_v4 import CACHE, FIT, HOLD, RULES, RUN, STATIONS_V4, data, guard, io, verify
from slit_lip_track_net_v4 import TrackerV4, objective

EPOCHS,BATCH,SEED = 18,12,4406
REG = RUN/'training_registration.json'


def files_for_fit(receipts,view):
    files = {}
    for r in receipts:
        i = r['index']
        if r['view']!=view or i not in FIT:
            continue
        if i in files or r['file']!=f'ep{i:05d}_{view}.npz' or r['role']!='fit':
            raise ValueError('fit file not uniquely bound to training split')
        files[i] = data.checked(CACHE/r['file'],r['sha256'])
    if set(files)!=FIT:
        raise ValueError('incomplete fit split')
    return files


def blocks(keys,files):
    payload = {k:[] for k in ('rgb','z','k','mask','xy','ok','locator')}
    refs = []
    for i in keys:
        with np.load(files[i],allow_pickle=False) as a:
            n,r = len(a['k']),int(a['ref'])
            refs.extend(len(refs)+np.minimum(np.arange(n),r))
            for k in payload:
                if k=='locator':
                    mask = payload['mask'][-1]
                    corridor = ((mask==1)|(mask==2)|(mask==3)|(mask==5))
                    payload[k].append(corridor.reshape(n,48,8,48,8).any((2,4)))
                else:
                    payload[k].append(a[k])
    return {k:torch.from_numpy(np.concatenate(v)) for k,v in payload.items()},np.array(refs)


def paired_inputs(rgb,z):
    color = rgb.permute(0,3,1,2).float()/255
    depth = z[:,None]*4
    return torch.cat((torch.cat((color,depth),1),torch.cat((color,torch.zeros_like(depth)),1))).contiguous(
        memory_format=torch.channels_last)


def epoch(model,opt,files,rng):
    n,ls = 0,[]
    for keys in np.array_split(rng.permutation(sorted(files)),76):
        d,indices = blocks(keys,files)
        for ids in np.array_split(rng.permutation(len(indices)),(len(indices)+BATCH-1)//BATCH):
            ref = indices[ids]
            def both(k,i):
                x = d[k][i].cuda()
                return torch.cat((x,x))
            old = paired_inputs(d['rgb'][ref].cuda(),d['z'][ref].cuda())
            new = paired_inputs(d['rgb'][ids].cuda(),d['z'][ids].cuda())
            coarse = torch.cat((both('locator',ref),both('locator',ids)))[:,None].float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = model(old,new,both('k',ids))
            loss = objective(pred,both('mask',ids),both('xy',ids),both('xy',ref),both('ok',ids),both('ok',ref),coarse)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            ls.append(loss.detach()*len(ids))
            n += len(ids)
    return n,float(torch.stack(ls).sum()/n)


def main():
    guard('D_train',training=True)
    verify()
    manifest = io.read(RUN/'cache.json')
    reg = io.read(data.checked(RUN/'cache_registration.json',manifest['registration_sha256']))
    if (set(reg['fit'])!=FIT or set(reg['held_out'])!=HOLD or reg['release_criteria']!=RULES or
        reg['epochs_per_view']!=EPOCHS or tuple(reg['stations'])!=STATIONS_V4 or len(manifest['receipts'])!=640):
        raise ValueError('unbound cache')
    for f,h in reg['sources'].items():
        data.checked(io.HERE/f,h)
    files = {v:files_for_fit(manifest['receipts'],v) for v in data.VIEWS}
    totals = {v:sum(r['frames'] for r in manifest['receipts'] if r['view']==v and r['index'] in FIT) for v in data.VIEWS}
    io.write(REG,dict(cache_sha256=data.sha(RUN/'cache.json'),criteria_sha256=data.sha(RUN/'cache_registration.json'),
        epochs=EPOCHS,seed=SEED,batch_per_stream=BATCH,stations=STATIONS_V4,training_frames=totals,
        fit=sorted(FIT),held_out=sorted(HOLD),sigma_heat_px=1.5,architecture='Independent Main/HD residual UNets. '
        'Only paired optical inputs and K; full-field learned locator, native tiles, multiscale bidirectional '
        'local correlations and residual features. Native-resolution forward/backward fields. Fixed epoch 18.',
        optimizer='AdamW .0006, clip2, cosine eta_min=.000015',criteria=RULES,
        sources=io.sources('cache_s1b_v4.py','slit_lip_track_net_v4.py','train_slit_lip_tracker_v4.py',
                           'detector_v4_1.py','slit_lip_track_net.py','slit_lip_track_net_v3.py',
                           's1b_reader_v4.py','s1b_planes_v4.py','eval_s1b_v4.py')))
    torch.set_num_threads(2)
    weights = {}
    for vi,v in enumerate(data.VIEWS):
        torch.manual_seed(SEED+vi)
        rng = np.random.default_rng(SEED+vi)
        net = TrackerV4(v).cuda().to(memory_format=torch.channels_last).train()
        opt = torch.optim.AdamW(net.parameters(),lr=.0006,fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.000015)
        for j in range(1,EPOCHS+1):
            start = time.monotonic()
            n,loss = epoch(net,opt,files[v],rng)
            if n!=totals[v] or not np.isfinite(loss):
                raise ValueError('incomplete epoch')
            record = dict(view=v,epoch=j,frames_per_stream=n,loss=loss,lr=opt.param_groups[0]['lr'],seconds=time.monotonic()-start)
            io.write(RUN/f'{v}_epoch_{j:02d}.json',record)
            print(record,flush=True)
            sched.step()
        path = RUN/f's1b_tracker_v4_{v}.pt'
        with path.open('xb') as f:
            torch.save(dict(model=net.state_dict(),view=v,epoch=EPOCHS,registration_sha256=data.sha(REG)),f)
        weights[v] = data.sha(path)
    io.write(RUN/'fit.json',dict(weights=weights,epochs=EPOCHS,held_out_gradient_exposures=0,registration_sha256=data.sha(REG)))


if __name__=='__main__':
    main()
