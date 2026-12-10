"""Fit independent fixed-last-epoch native-tile networks; never load a held fold in a fit."""
import gc
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import s2u3b_protocol as c
from s2u3b_slit_net_v5 import SlitLipTrackNetV5
from slit_lip_track_net_v4 import objective
from train_stage2_u3a_v1 import image,tensor


def load(rows,view):
    n=sum(len(r['roles']) for r in rows);data={};refs=[];start=0
    for r in rows:
        names=r['roles'];end=start+len(names);rec=r['views'][view]
        assert rec['name']==f"ep{r['index']:05d}_{view}.npz"
        with np.load(c.checked(c.CACHE/rec['name'],rec['sha256']),allow_pickle=False) as a:
            for name in ('rgb','z','k','mask','xy','ok','loc'):
                x=a[name];assert len(x)==len(names)
                if name not in data:data[name]=np.empty((n,*x.shape[1:]),dtype=x.dtype)
                data[name][start:end]=x
        refs.extend(start+names.index('review_closed_ref' if name.startswith('review_closed') else 'loaded_ref') for name in names)
        start=end
    return data,np.array(refs)


def fit(rows,v,fold,spec,reg):
    rs=[r for r in rows if r['fold']!=fold];assert len(rs)==(160 if fold==-1 else 120)
    seed=spec['seed']+(v=='hd')+11*(fold+1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    d,refs=load(rs,v)
    model=SlitLipTrackNetV5(v)
    model.load_state_dict(torch.load(c.checked(c.INIT[v],c.PINS[c.INIT[v]]),map_location='cpu',weights_only=True)['model'])
    model.cuda().to(memory_format=torch.channels_last).train()
    opt=torch.optim.AdamW(model.parameters(),lr=spec['lr'],fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,spec['epochs'],eta_min=spec['eta_min'])
    logs=[]
    for epoch in range(spec['epochs']):
        start=monotonic();ls=[];order=rng.permutation(len(refs))
        for j in range(0,len(order),spec['batch']):
            ids=order[j:j+spec['batch']];ref=refs[ids]
            old=image(d['rgb'][ref],d['z'][ref]);new=image(d['rgb'][ids],d['z'][ids])
            coarse=tensor(np.concatenate((d['loc'][ref],d['loc'][ids])))[:,None].float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(old,new,tensor(d['k'][ids]))
            l=objective(pred,tensor(d['mask'][ids]),tensor(d['xy'][ids]),tensor(d['xy'][ref]),
                        tensor(d['ok'][ids]),tensor(d['ok'][ref]),coarse)
            l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step();ls.append(l.detach()*len(ids))
        value=float(torch.stack(ls).sum()/len(order));assert np.isfinite(value)
        logs.append(dict(epoch=epoch+1,seconds=monotonic()-start,loss=value,frames=len(order)))
        print(v,fold,logs[-1],flush=True);sched.step()
    fn=f'slit_v5_{v}'+('' if fold==-1 else f'_exclude{fold}')+'.pt'
    idx=[r['index'] for r in rs]
    with (c.MODEL/fn).open('xb') as f:
        torch.save(dict(model=model.state_dict(),view=v,registration=reg,fold=fold,fit_indices=idx,epoch=spec['epochs']),f)
    return dict(name=fn,sha256=c.sha(c.MODEL/fn),fit_indices=idx,epochs=logs)


def main():
    c.start('fit');spec=c.read(c.PROTO)['train'];cache=c.OUT/'train_cache.json';rows=c.read(cache)['rows']
    assert [r['index'] for r in rows]==list(range(160))
    pins=c.read(c.D/'delivery_manifest.json')['sha256']
    assert all(r['manifest_sha256']==pins[c.key(c.D/'D2_train'/f"ep{r['index']:05d}.json")] for r in rows)
    reg=c.OUT/'training_registration.json'
    c.put(reg,dict(protocol=c.sha(c.PROTO),cache=c.sha(cache),sources={n:c.sha(c.HERE/n) for n in (
        's2u3b_train_v5.py','s2u3b_train_cache.py','s2u3b_slit_net_v5.py','slit_lip_track_net_v4.py','train_stage2_u3a_v1.py')},
        folds={str(f):[r['index'] for r in rows if r['fold']==f] for f in range(4)}))
    assert torch.cuda.is_bf16_supported();torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    result={}
    for v in c.VIEWS:
        result[v]={}
        for fold in (*range(4),-1):
            r=fit(rows,v,fold,spec,c.sha(reg));result[v][str(fold)]=r
            c.put(c.OUT/f'fit_{v}_{fold}.json',r)
            gc.collect();torch.cuda.empty_cache()
    c.put(c.OUT/'backbones.json',dict(registration=c.sha(reg),weights=result))


if __name__=='__main__':main()
