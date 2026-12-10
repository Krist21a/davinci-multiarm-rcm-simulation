"""Paired optical U-Net. All heat and flow grids use aligned stride-four pixel centres."""
import torch
from torch import nn
import torch.nn.functional as F

from detector_v4_1 import Residual, conv, local_dsnt
from slit_lip_track_net_v4 import corr


class OutboardTrackerV2(nn.Module):
    def __init__(self,view):
        super().__init__()
        if view not in ('main','hd'):
            raise ValueError(view)
        self.patch=nn.PixelUnshuffle(4)
        self.enc=nn.Sequential(conv(64,16,1),Residual(16))
        self.mid=nn.Sequential(conv(16,24,3,2),Residual(24))
        self.low=nn.Sequential(conv(24,40,3,2),Residual(40),conv(40,48,3,2),Residual(48))
        self.K=nn.Linear(4,8)
        self.fuse=nn.Sequential(conv(48*2+9+8,48,1),Residual(48))
        self.decode=nn.Sequential(conv(48+24*2,32,1),Residual(32))
        self.fine=nn.Sequential(conv(32+16*2+9,24,1),Residual(24))
        self.head=nn.Conv2d(24,19,1)
        self.disp=nn.Conv2d(24,2,1)
        self.vis=nn.Linear(48,16)

    def forward(self,ref,cur,k):
        if ref.shape!=cur.shape or cur.ndim!=4 or cur.shape[1]!=4 or any(n<32 or n%32 for n in cur.shape[-2:]) or k.shape!=(len(cur),4):
            raise ValueError('native optical crop and K required')
        pair=torch.cat((ref,cur))
        a=self.enc(self.patch(pair).contiguous(memory_format=torch.channels_last))
        b=self.mid(a);c=self.low(b)
        def swap(x):
            return torch.cat(x.chunk(2)[::-1])
        K=self.K(k/k.new_tensor([cur.shape[-1],cur.shape[-2]]*2)).repeat(2,1)[:,:,None,None].expand(-1,-1,*c.shape[-2:])
        f=self.fuse(torch.cat((c,swap(c)-c,corr(c,swap(c)),K),1))
        d=self.decode(torch.cat((F.interpolate(f,size=b.shape[-2:],mode='nearest'),b,swap(b)-b),1))
        u=self.fine(torch.cat((F.interpolate(d,scale_factor=2,mode='nearest'),a,swap(a)-a,corr(a,swap(a))),1))
        logits=self.head(u.chunk(2)[1]);fw,bw=self.disp(u).chunk(2)
        return dict(mask=logits[:,:3],heat=logits[:,3:],visibility=self.vis(f.chunk(2)[1].amax((2,3))),forward=fw,backward=bw)


def sample(flow,xy):
    grid=(xy+.5)*(2/xy.new_tensor([flow.shape[-1]*4,flow.shape[-2]*4]))-1
    return F.grid_sample(flow.float(),grid[:,:,None],align_corners=False)[:,:,:,0].transpose(1,2)


def loss(out,mask,xy,valid,rxy,rv):
    h=out['heat'].float()
    # Invisible geometric coordinates do not enter any spatial/flow loss.
    xy=torch.where(valid[:,:,None],xy,0.);rxy=torch.where(rv[:,:,None],rxy,0.)
    local=(xy+.5)/4-.5
    ax=torch.arange(h.shape[-1],device=h.device);ay=torch.arange(h.shape[-2],device=h.device)
    gx=torch.exp(-.5*(ax-local[:,:,0,None]).square());gy=torch.exp(-.5*(ay-local[:,:,1,None]).square())
    g=gx[:,:,None,:]*gy[:,:,:,None]*valid[:,:,None,None]
    p=h.sigmoid()
    pos=(g*(1-p).square()*F.softplus(-h)).sum()/g.sum().clamp_min(1)
    neg=(1-g).pow(4)*p.square()*F.softplus(h)
    heat=pos+2*neg.mean()+.25*neg.flatten(2).amax(2).mean()
    pred=local_dsnt(h,torch.minimum(local.round().long().clamp_min(0), torch.tensor([h.shape[-1]-1,h.shape[-2]-1],device=h.device)))
    coord=(F.smooth_l1_loss(pred,local,reduction='none',beta=.25)*valid[:,:,None]).sum()/(2*valid.sum()).clamp_min(1)
    mask=mask.long()
    weights=h.new_tensor([1.,5.,6.])
    seg=F.cross_entropy(out['mask'].float(),mask,weight=weights,ignore_index=255,reduction='sum')
    seg=seg/(weights[mask.clamp(0,2)]*(mask!=255)).sum().clamp_min(1)
    active=valid&rv;delta=xy-rxy
    fl=h.new_zeros(())
    for field,x,target in (('forward',rxy,delta),('backward',xy,-delta)):
        fl+=(F.smooth_l1_loss(sample(out[field],x),target,reduction='none')*active[:,:,None]).sum()/(4*active.sum()).clamp_min(1)
    return heat+coord+seg+.75*F.binary_cross_entropy_with_logits(out['visibility'].float(),valid.float())+.45*fl
