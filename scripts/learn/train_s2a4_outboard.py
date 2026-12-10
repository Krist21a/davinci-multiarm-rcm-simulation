"""Independent fixed-final fits, D_train only. Geometric supervision ends at cache construction."""
from concurrent.futures import ProcessPoolExecutor
import gc
import sys
from time import monotonic

import numpy as np
from scipy import ndimage
import torch

from markerless_stage1_data import native_crop
from raster_v3_1 import kernel
from render_twin_unprinted import _SURFACE_TRIS
from s2a2_outer import sanitize
import s2a4_io as io
from s2a4_outboard_net import OutboardTrackerV1, loss

EPOCHS,BATCH=16,12
ANCHORS=np.array([r*24+c for r in (4,6,8,10) for c in (1,9,14,22)])
FACES=np.ascontiguousarray([f for f,_ in _SURFACE_TRIS],dtype=np.int32)
EDGES=np.array([[a*336+b for a,b in edges] for _,edges in _SURFACE_TRIS])


def targets(cam,alive,z,k,oldmask,rgb):
    valid=np.isfinite(z)&(z>0)
    mask=np.where(valid,0,255).astype(np.uint8)
    xy=np.zeros((16,2),'f4');seen=np.zeros(16,bool)
    if len(cam):
        q=np.divide(1.,cam[:,2],out=np.zeros(len(cam)),where=cam[:,2]>1e-5)
        uv=k[2:]-cam[:,:2]*q[:,None]*k[:2]
        active=np.all(np.isin(EDGES,alive),axis=1)
        truth=np.full(z.shape,np.inf)
        kernel()(np.ascontiguousarray(np.column_stack((uv,q))),np.ascontiguousarray(FACES[active]),int(active.sum()),384,384,0.,truth)
        inside=np.isfinite(truth)
        mask[ndimage.binary_dilation(inside,iterations=1)]=255
        sheet=inside&valid&(abs(z-truth)<.003)
        mask[sheet]=1
        # Depth-proven near foreground over the projected sheet plus achromatic metal;
        # leave ambiguous foreground unlabelled. CAD-confirmed jaw labels are independent.
        x=rgb.astype('i2');metal=(x.max(2)-x.min(2)<=25)&(x.max(2)>35)
        mask[inside&valid&(z<truth-.003)&metal]=2
        pts=uv[ANCHORS]
        ons=np.isfinite(pts).all(1)&(pts>=0).all(1)&(pts<=383).all(1)&(q[ANCHORS]>0)
        xx,yy=np.rint(np.where(ons[:,None],pts,0)).astype(int).T
        seen=ons&valid[yy,xx]&(abs(z[yy,xx]-cam[ANCHORS,2])<.003)
        xy[seen]=pts[seen]
    mask[(oldmask==4)&valid&(mask!=1)]=2
    return mask[2::4,2::4].copy(),xy,seen


def init():
    global G,REG
    G,REG=io.roots('cache')


def prep(i):
    ep=io.manifest(G,REG,i);fs=ep['frames'];names=[f['name'] for f in fs]
    r=names.index(ep['reference_frame']);last=len(fs)-1
    ids=sorted({0,r,*np.linspace(r+1,last,min(8,last-r),dtype=int).tolist()})
    assert not fs[0]['has_sheet'] and fs[r]['has_sheet'] and i in io.FIT
    arrays={}
    for v in ('main','hd'):
        rec=REG['cache'][v][str(i)];p=io.V4/rec['file'];G.allow.add(p)
        assert rec['role']=='fit' and rec['frames']==len(fs) and rec['ref']==r
        with np.load(io.checked(p,rec['sha256']),allow_pickle=False) as a:
            arrays[v]={k:a[k][ids] for k in ('rgb','z','k','mask')}
            arrays[v]['labels']=[];arrays[v]['erased']=0
    for j,idx in enumerate(ids):
        with io.packet(G,ep,fs[idx]) as raw:
            nodes=raw['label_nodes'].reshape(-1,3);edges=raw['label_tissue_alive'].reshape(-1,3)
            live=edges[edges[:,2]>0,:2].astype(int);alive=live.min(1)*336+live.max(1)
            for v,prefix in (('main',''),('hd','hd_')):
                arr=arrays[v];crop,k=native_crop(raw[prefix+'intrinsics'])
                rgb=arr['rgb'][j];z=arr['z'][j]
                if not np.array_equal(k,arr['k'][j]) or not np.array_equal(rgb,raw[prefix+'rgb'][crop]):
                    raise ValueError('sensor cache registration')
                clean,decoded,audit=sanitize(rgb,z)
                arr['erased']+=audit['erased_px'];arr['rgb'][j]=clean;arr['z'][j]=decoded
                cam=(nodes-raw[prefix+'cam_t'])@raw[prefix+'cam_R']
                m,xy,ok=targets(cam,alive,raw[prefix+'depth'][crop],k,arr['mask'][j],rgb)
                arr['labels'].append((m,xy,ok))
    receipts={}
    for v,arr in arrays.items():
        mask,xy,ok=map(np.stack,zip(*arr['labels']))
        p=io.CACHE/f'ep{i:05d}_{v}.npz';G.writes.add(p);G.allow.add(p)
        with p.open('xb') as out:
            np.savez(out,rgb=arr['rgb'],z=arr['z'],k=arr['k'],mask=mask,xy=xy,ok=ok,
                     ref=np.array([ids.index(r) if j>=r else t for t,j in enumerate(ids)]))
        receipts[v]=dict(file=p.name,sha256=io.sha(p),class_pixels={str(k):int((mask==k).sum()) for k in (0,1,2,255)},
            visible_by_anchor=ok.sum(0).tolist(),erased_optical_px=arr['erased'])
    return dict(ep=i,frame_names=[names[j] for j in ids],source_sha256=[fs[j]['sha256'] for j in ids],views=receipts)


def cache():
    _,reg=io.roots('cache')
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        records=[]
        for r in pool.map(prep,sorted(io.FIT)):
            records.append(r)
            if len(records)%32==0:
                print('authenticated training episodes',len(records),flush=True)
    assert {r['ep'] for r in records}==io.FIT
    io.put(io.OUT/'cache.json',dict(registration_sha256=io.sha(io.OUT/'registration.json'),records=records,
        frame_pairs_per_epoch=sum(len(r['frame_names']) for r in records),holdout_reads=0))


def tensors(g,records,v):
    n=sum(len(r['frame_names']) for r in records);out={};refs=[];start=0
    for r in records:
        i=r['ep'];assert i in io.FIT
        rec=r['views'][v];p=io.CACHE/rec['file'];g.allow.add(p)
        with np.load(io.checked(p,rec['sha256']),allow_pickle=False) as a:
            size=len(r['frame_names']);refs.extend(start+a['ref'])
            for k in ('rgb','z','k','mask','xy','ok'):
                ar=a[k]
                if k not in out:
                    out[k]=np.empty((n,*ar.shape[1:]),dtype=ar.dtype)
                out[k][start:start+size]=ar
            start+=size
    assert start==n
    return {k:torch.from_numpy(v) for k,v in out.items()},np.array(refs)


def train():
    g,r=io.roots('train')
    receipt=io.read(io.OUT/'cache.json')
    assert receipt['registration_sha256']==io.sha(io.OUT/'registration.json') and {x['ep'] for x in receipt['records']}==io.FIT
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('native CUDA BF16 required')
    torch.set_num_threads(2);weights={}
    for vi,v in enumerate(('main','hd')):
        seed=41041+vi;torch.manual_seed(seed);rng=np.random.default_rng(seed)
        d,refs=tensors(g,receipt['records'],v)
        net=OutboardTrackerV1(v).cuda().to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(net.parameters(),lr=.0008,fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00003)
        def images(ids):
            x=d['rgb'][ids].cuda().permute(0,3,1,2).float()/255
            return torch.cat((x,d['z'][ids].cuda()[:,None]*4),1).contiguous(memory_format=torch.channels_last)
        for e in range(EPOCHS):
            t=monotonic();ls=[];perm=rng.permutation(len(refs))
            for beg in range(0,len(perm),BATCH):
                ids=perm[beg:beg+BATCH];ri=refs[ids];opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=net(images(ri),images(ids),d['k'][ids].cuda())
                obj=loss(out,d['mask'][ids].cuda(),d['xy'][ids].cuda(),d['ok'][ids].cuda(),
                         d['xy'][ri].cuda(),d['ok'][ri].cuda())
                obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
                ls.append(obj.detach()*len(ids))
            avg=float(torch.stack(ls).sum()/len(refs));assert np.isfinite(avg)
            record=dict(epoch=e+1,view=v,loss=avg,lr=opt.param_groups[0]['lr'],pairs=len(refs),seconds=monotonic()-t)
            io.put(io.OUT/f'train_{v}_{e+1:02d}.json',record);print(record,flush=True);sched.step()
        p=io.CACHE/f'outboard_tracker_v1_{v}.pt';g.writes.add(p)
        with p.open('xb') as out:
            torch.save(dict(view=v,epoch=EPOCHS,registration_sha256=receipt['registration_sha256'],model=net.state_dict()),out)
        g.allow.add(p);weights[v]=dict(file=p.as_posix(),sha256=io.sha(p),parameters=sum(x.numel() for x in net.parameters()))
        del d,net,opt,sched;gc.collect();torch.cuda.empty_cache()
    io.put(io.OUT/'fit.json',dict(weights=weights,epochs=EPOCHS,fit=sorted(io.FIT),heldout_gradients=0,
        cache_sha256=io.sha(io.OUT/'cache.json'),registration_sha256=receipt['registration_sha256']))


if __name__=='__main__':
    {'cache':cache,'train':train}[sys.argv[1]]()
