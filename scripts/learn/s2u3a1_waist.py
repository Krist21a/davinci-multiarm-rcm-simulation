"""Change only the supervised material stations; reuse the exact optical training recipe."""
from pathlib import Path
from types import SimpleNamespace
import gc

import numpy as np
import torch

import s2u3a1_protocol as cfg
import s2u3a_outboard_reader_v2 as base
import s2u3a_inference_v1 as inf
import train_stage2_u3a_v1 as training
from s2u3a_detector_world_b import bind,native_crop
from s2u3a_outboard_net_v2 import OutboardTrackerV2,loss


def chosen():
    p=cfg.read(cfg.PROTO);assert p['physics_sha256']==cfg.sha(cfg.PHYS)
    r=tuple(p['locked_rows']);assert r in cfg.ROWS[1:]
    return r


def reader(rows):
    decide=bind(base.decide,ROWS=tuple(rows))
    return bind(inf.observe,outboard=SimpleNamespace(reference=base.reference,decide=decide,
                measure=bind(base.measure,decide=decide)))


def train():
    g=cfg.start('train');rr=chosen();spec=cfg.read(cfg.PROTO)['training']
    cache=cfg.old.OUT/'cache.json';parent=cfg.read(cfg.PARENT)
    rows=cfg.read(cfg.checked(cache,parent['sha256'][cfg.key(cache)]))['rows']
    assert len(rows)==160
    stations={v:[] for v in cfg.VIEWS};vis={v:[] for v in cfg.VIEWS};hashes=[]
    signed=cfg.read(cfg.D/'delivery_manifest.json')['sha256']
    for m,h in cfg.old.episodes(g,'D2_train'):
        e=m['episode'];i=e['index'];rec=rows[i]
        assert h==rec['manifest_sha256'] and rec['index']==i and [f['role'] for f in m['frames']]==rec['roles'];hashes.append(h)
        for v in cfg.VIEWS:g.allowed.add(cfg.old.CACHE/rec['views'][v]['name'])
        for f in m['frames']:
            with cfg.old.packet(g,m,f) as a:
                nodes=a['label_nodes'][np.ix_(rr,base.COLS)].reshape(16,3)
                for v,p in zip(cfg.VIEWS,('','hd_')):
                    sl,k=native_crop(a[p+'intrinsics']);z=a[p+'depth'][sl]
                    cam=(nodes-a[p+'cam_t'])@a[p+'cam_R'];uv=k[2:]-k[:2]*cam[:,:2]/cam[:,2,None]
                    good=(cam[:,2]>0)&(uv>=0).all(1)&(uv<=z.shape[0]-1).all(1)
                    x,y=np.rint(np.where(good[:,None],uv,0)).astype(int).T;good&=(z[y,x]>0)&(abs(cam[:,2]-z[y,x])<.003)
                    stations[v].append(np.where(good[:,None],uv,0).astype('f4'));vis[v].append(good)
    src=Path(__file__);reg=cfg.OUT/'waist_train_binding.json'
    cfg.put(reg,dict(source=cfg.sha(src),protocol=cfg.sha(cfg.PROTO),row_lock=rr,cache=cfg.sha(cache),train_manifests=hashes,
        old_recipe_sha256=signed.get(cfg.key(cfg.HERE/'train_stage2_u3a_v1.py'),parent['sha256'][cfg.key(cfg.HERE/'train_stage2_u3a_v1.py')])))
    assert torch.cuda.is_bf16_supported();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');weights={}
    for vi,v in enumerate(cfg.VIEWS):
        seed=spec['seed']+vi;torch.manual_seed(seed);rng=np.random.default_rng(seed)
        d,pairs=training.arrays(rows,v,'outboard');assert len(d['z'])==len(vis[v])==2797
        d.update(station=np.stack(stations[v]),station_ok=np.stack(vis[v]))
        net=OutboardTrackerV2(v).cuda().to(memory_format=torch.channels_last).train()
        opt=torch.optim.AdamW(net.parameters(),lr=.0008,fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,spec['epochs'],eta_min=.00003);logs=[]
        for ep in range(spec['epochs']):
            perm=rng.permutation(len(pairs));ls=[]
            for j in range(0,len(perm),spec['batch']):
                ids=perm[j:j+spec['batch']];opt.zero_grad(set_to_none=True)
                inp,targets=training.optical_batch(d,[pairs[i] for i in ids],rng,ep)
                with torch.autocast('cuda',dtype=torch.bfloat16):out=net(*inp)
                l=loss(out,*targets);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step();ls.append(l.detach()*len(ids))
            value=float(torch.stack(ls).sum()/len(perm));assert np.isfinite(value)
            logs.append(dict(epoch=ep+1,loss=value,pairs=len(perm),lr=opt.param_groups[0]['lr']));sched.step()
            if (ep+1)%6==0:print(v,ep+1,value,flush=True)
        path=cfg.MODEL/f'outboard_v2_1_{v}.pt'
        with path.open('xb') as h:torch.save(dict(model=net.state_dict(),view=v,rows=rr,train_binding=cfg.sha(reg),training=spec,epoch=ep+1),h)
        weights[v]=dict(path=path.as_posix(),sha256=cfg.sha(path),epochs=logs)
        del d,net,opt,sched;gc.collect();torch.cuda.empty_cache()
    cfg.put(cfg.OUT/'waist_weights.json',dict(weights=weights,rows=rr,protocol=cfg.sha(cfg.PROTO),train_binding=cfg.sha(reg)))


if __name__=='__main__': train()
