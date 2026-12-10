"""Fixed-final, camera-specific fits. Read only authenticated D2_train caches."""
import gc
import sys
from time import monotonic

import numpy as np
import torch

import s2u3a_io_v1 as io
from detector_v4_1 import objective
from s2u3a_detector_world_b import DetectorWorldB
from s2u3a_outboard_net_v2 import OutboardTrackerV2,loss


def arrays(rows,v,kind):
    keys=('rgb','z','k','mask','station','station_ok') if kind=='outboard' else ('rgb','z','xy','ok','amodal','visible')
    n=io.FRAMES['D2_train'];d={};pairs=[];start=0
    for r in rows:
        fs=r['roles'];end=start+len(fs);rec=r['views'][v]
        assert rec['name']==f"ep{r['index']:05d}_{v}.npz" and fs.count('loaded_ref')==fs.count('review_closed_ref')==1
        with np.load(io.checked(io.CACHE/rec['name'],rec['sha256']),allow_pickle=False) as a:
            for name in keys:
                ar=a[name];assert len(ar)==len(fs)
                if name not in d: d[name]=np.empty((n,*ar.shape[1:]),dtype=ar.dtype)
                d[name][start:end]=ar
        ref=start+fs.index('loaded_ref');review=start+fs.index('review_closed_ref')
        pairs.extend((ref,start+i,None) for i,role in enumerate(fs) if role in (*io.WORK,'loaded_ref'))
        pairs.append((review,start+fs.index('review_closed'),None))
        pairs.append((ref,ref,rec['bg']))
        start=end
    assert start==n
    return d,pairs


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda')


def image(rgb,z):
    return torch.cat((tensor(rgb).permute(0,3,1,2).float()/255,tensor(z)[:,None]*4),1).contiguous(memory_format=torch.channels_last)


def shift(a,dx,dy,fill):
    out=np.full_like(a,fill);h,w=a.shape[:2]
    out[max(dy,0):min(h+dy,h),max(dx,0):min(w+dx,w)]=a[max(-dy,0):min(h-dy,h),max(-dx,0):min(w-dx,w)]
    return out


def optical_batch(d,pairs,rng,epoch):
    fields=[[] for _ in range(10)]
    for ri,ci,bg in pairs:
        dx,dy=(rng.integers(-4,5,2)*4).tolist();gain=rng.uniform(.92,1.08);bias=rng.uniform(-6,6)
        def frame(i,negative):
            rgb,z,mask,xy,ok=[d[n][i] for n in ('rgb','z','mask','station','station_ok')]
            if negative:
                by,bx=bg
                rep=rgb.shape[0]//64
                rgb=np.tile(rgb[by:by+64,bx:bx+64],(rep,rep,1));z=np.tile(z[by:by+64,bx:bx+64],(rep,rep))
                mask=np.zeros_like(mask);xy=np.zeros_like(xy);ok=np.zeros_like(ok)
            # Same augmentation on the pair; never paste a truth-shaped mask into sensor channels.
            lut=np.clip(np.arange(256)*gain+bias,0,255).astype('u1')
            rgb=shift(lut[rgb],dx,dy,0);z=shift(z,dx,dy,0);xy=xy+np.array([dx,dy],dtype='f4')
            return rgb,z,shift(mask,dx//4,dy//4,255),xy,ok&(xy>=0).all(1)&(xy<z.shape[0]).all(1)
        rr,rz,_,rx,rv=frame(ri,bg is not None and epoch%2==0)
        cr,cz,cm,cx,cv=frame(ci,bg is not None)
        k=d['k'][ci].copy();k[2:]+=[dx,dy]
        for field,val in zip(fields,(rr,rz,cr,cz,k,cm,cx,cv,rx,rv),strict=True): field.append(val)
    rr,rz,cr,cz,k,cm,cx,cv,rx,rv=map(np.stack,fields)
    return (image(rr,rz),image(cr,cz),tensor(k)),tuple(map(tensor,(cm,cx,cv,rx,rv)))


def train():
    io.start('train')
    proto=io.read(io.PROTO);cache=io.read(io.OUT/'cache.json')
    old=io.read(io.checked(io.OUT/'cache_registration.json',cache['registration']))
    for n,h in old['sources'].items(): io.checked(io.ROOT/n,h)
    rows=cache['rows'];assert [r['index'] for r in rows]==list(range(160))
    hashes=io.read(io.D/'delivery_manifest.json')['sha256']
    assert all(hashes[io.key(io.D/'D2_train'/f"ep{r['index']:05d}.json")]==r['manifest_sha256'] for r in rows)
    src={io.key(io.HERE/n):io.sha(io.HERE/n) for n in ('train_stage2_u3a_v1.py','s2u3a_detector_world_b.py',
                                                        's2u3a_outboard_net_v2.py','s2u3a_outboard_reader_v2.py')}
    reg=io.OUT/'training_registration.json'
    io.put(reg,dict(protocol_sha256=io.sha(io.PROTO),cache_sha256=io.sha(io.OUT/'cache.json'),sources=src,
                    train_manifests_sha256=[r['manifest_sha256'] for r in rows],fixed_final=True))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');weights={}
    for kind in ('outboard','detector'):
        spec=proto[kind+'_fit']
        for vi,v in enumerate(io.VIEWS):
            seed=spec['seed']+vi;torch.manual_seed(seed);rng=np.random.default_rng(seed);d,pairs=arrays(rows,v,kind)
            if kind=='outboard':
                net=OutboardTrackerV2(v);lr=.0008;eta=.00003;batch=spec['batch'];n=len(pairs)
            else:
                net=DetectorWorldB(v);lr=.0002;eta=.00001;batch=spec['batch_per_stream'];n=len(d['z'])
                net.load_state_dict(torch.load(io.checked(io.DET/f'detector_v4_{v}.pt',io.PINS[io.DET/f'detector_v4_{v}.pt']),
                    map_location='cpu',weights_only=True)['model'],strict=True)
            net=net.train().cuda().to(memory_format=torch.channels_last)
            opt=torch.optim.AdamW(net.parameters(),lr=lr,fused=True)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,spec['epochs'],eta_min=eta)
            for ep in range(spec['epochs']):
                perm=rng.permutation(n);ls=[];tick=monotonic()
                for start in range(0,n,batch):
                    ids=perm[start:start+batch];opt.zero_grad(set_to_none=True)
                    if kind=='outboard':
                        inp,targets=optical_batch(d,[pairs[i] for i in ids],rng,ep)
                        with torch.autocast('cuda',dtype=torch.bfloat16): out=net(*inp)
                        l=loss(out,*targets)
                    else:
                        x=image(d['rgb'][ids],d['z'][ids]);mono=x.clone();mono[:,3]=0
                        masks=tensor(np.stack((d['visible'][ids],d['amodal'][ids]),1)).repeat(2,1,1,1)
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            out=net(torch.cat((x,mono)));l=objective(out,tensor(d['xy'][ids]).repeat(2,1,1),tensor(d['ok'][ids]).repeat(2,1),masks)
                    l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step();ls.append(l.detach()*len(ids))
                val=float(torch.stack(ls).sum()/n);assert np.isfinite(val)
                log=dict(module=kind,view=v,epoch=ep+1,n=n,loss=val,seconds=monotonic()-tick,lr=opt.param_groups[0]['lr'])
                io.put(io.OUT/f'fit_{kind}_{v}_{ep+1:02d}.json',log);print(log,flush=True);sched.step()
            name=('outboard_v2_' if kind=='outboard' else 'detector_v4_2_world_b_')+v+'.pt'
            path=io.MODELS/name
            with path.open('xb') as h: torch.save(dict(model=net.state_dict(),view=v,kind=kind,training=spec,epoch=spec['epochs'],
                training_registration_sha256=io.sha(reg),cache_sha256=io.sha(io.OUT/'cache.json')),h)
            weights[kind+'_'+v]=dict(path=path.as_posix(),sha256=io.sha(path))
            del d,net,opt,sched;gc.collect();torch.cuda.empty_cache()
    io.put(io.OUT/'frozen_weights.json',dict(weights=weights,registration_sha256=io.sha(reg),protocol_sha256=io.sha(io.PROTO),
          held_out_gradients=0,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__)))


if __name__=='__main__': train()
