"""Full-field optical localizer and native-pixel residual U-Net. Neither stage takes pose/labels."""
from types import FunctionType, SimpleNamespace
import numpy as np
import markerless_tool_pose_v4_2 as frozen
import raster_v3_1 as raster
import torch
from torch import nn
import torch.nn.functional as F


def native_crop(intr):
    w,h,f,far=map(float,intr)
    if (w,h) not in ((640.,480.),(1280.,960.)) or min(f,far)<=0: raise ValueError('native intrinsics required')
    size=384 if w==640 else 512
    x,y=(int(w)-size)//2,(int(h)-size)//2
    return np.s_[y:y+size,x:x+size],np.array([f,f,w/2-x-.5,h/2-y-.5],dtype=np.float32)


def bind(fn,**updates):
    clone=FunctionType(fn.__code__,dict(fn.__globals__,**updates),fn.__name__,fn.__defaults__,fn.__closure__)
    clone.__kwdefaults__=fn.__kwdefaults__
    return clone


class Jaws(raster.Jaws):
    def __init__(self,cad,size):
        super().__init__(cad)
        if size not in (384,512): raise ValueError('unexpected raster size')
        self.render=bind(raster.Jaws.render,data=SimpleNamespace(SIZE=size)).__get__(self,Jaws)


class Reader(frozen.Reader):
    estimate=bind(frozen.Reader.estimate,old=SimpleNamespace(native_crop=native_crop))
    def __init__(self,cad,features,size):
        super().__init__(cad,features)
        self.mesh=Jaws(cad,size)


def conv(i,o,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,k,stride,k//2,bias=False),nn.GroupNorm(8,o),nn.SiLU())


class Residual(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.block = nn.Sequential(conv(n,n),nn.Conv2d(n,n,3,padding=1,bias=False),nn.GroupNorm(8,n))

    def forward(self,x):
        return F.silu(x+self.block(x))


def tile(t,origin,size):
    b,c,h,w = t.shape
    offset = torch.arange(size,device=t.device)
    y,x = origin[:,1,None]+offset,origin[:,0,None]+offset
    idx = (y[:,:,None]*w+x[:,None,:]).reshape(b,1,-1).expand(b,c,-1)
    return t.reshape(b,c,-1).gather(2,idx).reshape(b,c,size,size)


class DetectorWorldB(nn.Module):
    def __init__(self,view):
        super().__init__()
        if view not in ('main','hd'):
            raise ValueError('registered camera required')
        self.size = 96 if view=='main' else 128
        self.global_net = nn.Sequential(nn.PixelUnshuffle(8),conv(256,32,1),Residual(32),Residual(32))
        self.loc = nn.Conv2d(32,1,1)
        self.stem = nn.Sequential(nn.PixelUnshuffle(4),conv(64,48,1),Residual(48))
        self.down = nn.Sequential(conv(48,72,3,2),Residual(72))
        self.deep = nn.Sequential(conv(72,96,3,2),Residual(96),Residual(96))
        self.up1 = nn.Sequential(conv(168,72,1),Residual(72))
        self.up2 = nn.Sequential(conv(120,64,1),Residual(64))
        self.head = nn.Sequential(nn.Conv2d(64,34*16,1),nn.PixelShuffle(4))
        self.vis = nn.Linear(96,32)

    def forward(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(4,384 if self.size==96 else 512,384 if self.size==96 else 512):
            raise ValueError('registered native sensor crop required')
        coarse = self.loc(self.global_net(x))
        # The crop origin is chosen solely by the optical head, also during training.
        prob = coarse[:,0].detach().float().sigmoid()
        b,h,w = prob.shape
        peak = F.avg_pool2d(prob[:,None],3,1,1).flatten(1).argmax(1)
        yy = torch.arange(h,device=x.device)[None,:,None]
        xx = torch.arange(w,device=x.device)[None,None,:]
        near = ((yy-(peak//w)[:,None,None]).abs()<=7)&((xx-(peak%w)[:,None,None]).abs()<=7)
        mass = prob.pow(4)*near
        den = mass.sum((1,2)).clamp_min(1e-12)
        centre = torch.stack(((mass*xx).sum((1,2))/den,(mass*yy).sum((1,2))/den),1)
        origin = ((centre+.5)*8-self.size/2).round().long().clamp(0,x.shape[-1]-self.size)
        u = self.stem(tile(x,origin,self.size))
        v = self.down(u)
        d = self.deep(v)
        mid = self.up1(torch.cat((v,F.interpolate(d,size=v.shape[-2:],mode='nearest')),1))
        high = self.up2(torch.cat((u,F.interpolate(mid,size=u.shape[-2:],mode='nearest')),1))
        y = self.head(high)
        return coarse,y[:,:2],y[:,2:],self.vis(d.amax((2,3))),origin


def local_dsnt(heat,centre):
    b,n,h,w = heat.shape
    off = torch.arange(-2,3,device=heat.device)
    dy,dx = torch.meshgrid(off,off,indexing='ij')
    x,y = centre[:,:,0,None]+dx.flatten(),centre[:,:,1,None]+dy.flatten()
    good = (x>=0)&(x<w)&(y>=0)&(y<h)
    ids = y.clamp(0,h-1)*w+x.clamp(0,w-1)
    patch = heat.flatten(2).gather(2,ids).float().masked_fill(~good,-torch.inf)
    weight = patch.softmax(2)
    return torch.stack(((weight*x).sum(2),(weight*y).sum(2)),2)


def mask_loss(logits,target):
    logits = logits.float()
    pos,neg = target==1,target==0
    axes = (0,2,3)
    bce = (F.softplus(-logits)*pos).sum(axes)/pos.sum(axes).clamp_min(1)
    bce += (F.softplus(logits)*neg).sum(axes)/neg.sum(axes).clamp_min(1)
    p = logits.sigmoid()
    dice = (2*(p*pos).sum(axes)+1)/((p*(pos|neg)).sum(axes)+pos.sum(axes)+1)
    return (bce+1-dice).mean()


def objective(out,xy,ok,targets):
    coarse,masks,heat,visibility,origin = out
    size = heat.shape[-1]
    aux = F.max_pool2d((targets[:,1:2]==1).float(),8,8)
    m = mask_loss(coarse,aux)+mask_loss(masks,tile(targets,origin,size))
    local = xy-origin[:,None]
    seen = ok&(local>=0).all(2)&(local<size).all(2)
    f = heat.float()
    axis = torch.arange(size,device=f.device)
    dx = (axis-local[:,:,0,None]).square()
    dy = (axis-local[:,:,1,None]).square()
    g = torch.exp(-dx/4.5)[:,:,None,:]*torch.exp(-dy/4.5)[:,:,:,None]*seen[:,:,None,None]
    # Focal negative term keeps the many easy background pixels from overwhelming subpixel positives.
    p = f.sigmoid()
    pos = (g*(1-p).square()*F.softplus(-f)).sum()/g.sum().clamp_min(1)
    neg = ((1-g).pow(4)*p.square()*F.softplus(f)).mean()
    # Include the largest off-target response per feature, not just the mean over easy pixels.
    hard = (F.softplus(f)*(1-g).pow(4)).flatten(2).amax(2).mean()
    estimate = local_dsnt(heat,local.round().long().clamp(0,size-1))
    dsnt = (F.smooth_l1_loss(estimate,local,reduction='none',beta=.25)*seen[:,:,None]).sum()/(2*seen.sum()).clamp_min(1)
    return m+pos+2*neg+.25*hard+dsnt+.5*F.binary_cross_entropy_with_logits(visibility.float(),seen.float())


@torch.no_grad()
def observations(out):
    _,seg,heat,vis,offset = out
    if len(heat)!=1:
        raise ValueError('one exposure required')
    size = heat.shape[-1]
    val,idx = heat.flatten(2).max(2)
    xy = local_dsnt(heat,torch.stack((idx%size,idx//size),2))+offset[:,None]
    x,y = offset[0].tolist()
    mask = torch.zeros((2,8*out[0].shape[-2],8*out[0].shape[-1]),device=seg.device,dtype=torch.bool)
    mask[:,y:y+size,x:x+size] = seg[0]>0
    return mask.cpu().numpy(),xy[0].cpu().numpy(),((val>0)&(vis>0))[0].cpu().numpy()
