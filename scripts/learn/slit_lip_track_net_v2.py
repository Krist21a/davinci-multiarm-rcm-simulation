"""Native-resolution optical landmarks and reference material stations; no stop head."""
import torch
from torch import nn
from torch.nn import functional as F

from slit_lip_track_net import correlate, motion_head, sample_flow, warp

STATIONS = (0,4,8,13)
SIGMA = 2.
N_KEYS = 3+2*len(STATIONS)


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())


def up(x,skip):
    return torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1)


class TrackerV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.high,self.mid,self.low = block(4,12),block(12,20,2),block(20,32,2)
        self.k = nn.Linear(4,8)
        self.fuse = block(104,32)
        self.decode_mid,self.decode_high = block(52,24),block(36,16)
        self.dense = nn.Conv2d(16,5+N_KEYS,1)
        self.vis = nn.Linear(64,N_KEYS)
        self.coarse,self.fine = motion_head(49),motion_head(25)

    def encode(self,x):
        h = self.high(x)
        m = self.mid(h)
        return h,m,self.low(m)

    def flow(self,a,b):
        coarse = self.coarse(correlate(F.avg_pool2d(a,2),F.avg_pool2d(b,2),3))
        d = 2*F.interpolate(coarse,size=a.shape[-2:],mode='bilinear',align_corners=False)
        return (d+self.fine(correlate(a,warp(b,d),2))).float()*4

    def forward(self,ref,cur,k):
        a = self.encode(ref)[-1]
        h,m,b = self.encode(cur)
        K = self.k(k/384).to(b.dtype)[:,:,None,None].expand(-1,-1,*b.shape[-2:])
        f = self.fuse(torch.cat((a,b,b-a,K),1))
        y = self.dense(self.decode_high(up(self.decode_mid(up(f,m)),h)))
        return dict(mask=y[:,:5],heat=y[:,5:],visibility=self.vis(torch.cat((f.amax((2,3)),f.mean((2,3))),1)),
                    forward=self.flow(a,b),backward=self.flow(b,a))


def gaussian_loss(logits,xy,ok):
    h,w = logits.shape[-2:]
    x = torch.arange(w,device=logits.device)[None,None,None,:]
    y = torch.arange(h,device=logits.device)[None,None,:,None]
    d2 = (x-xy[:,:,0,None,None]).square()+(y-xy[:,:,1,None,None]).square()
    target = torch.exp(-d2/(2*SIGMA**2))
    logits = logits.float()
    # Balance Gaussian mass against easy background without diluting tiny targets.
    p = logits.sigmoid()
    pos = (target*(1-p).square()*F.softplus(-logits)).sum((2,3))/target.sum((2,3)).clamp_min(1)
    neg = ((1-target)*p.square()*F.softplus(logits)).mean((2,3))
    return ((pos+neg)*ok).sum()/ok.sum().clamp_min(1)


def losses(pred,t):
    z = pred['mask'].float()
    mask = t['mask'].long()
    weights = z.new_tensor([.025,12.,2.,2.,3.])
    total = weights[mask.clamp_max(4)].masked_fill(mask==255,0).sum().clamp_min(1)
    seg = F.cross_entropy(z,mask,ignore_index=255,weight=weights,reduction='sum')/total
    xy,ok = t['to_xy'].reshape(-1,14,2,2),t['anchor_ok'].reshape(-1,14,2)
    points = torch.cat((t['points'],xy[:,STATIONS].flatten(1,2)),1)
    good = torch.cat((t['point_ok'],ok[:,STATIONS].flatten(1,2)),1)
    heat = gaussian_loss(pred['heat'],points,good)
    vis = F.binary_cross_entropy_with_logits(pred['visibility'].float(),good.float())
    anchor = t['track_ok']
    track = z.new_zeros(())
    for key,src,dst in (('forward','from_xy','to_xy'),('backward','to_xy','from_xy')):
        step = sample_flow(pred[key],t[src],mask.shape[-2:])
        residual = F.smooth_l1_loss(step,t[dst]-t[src],reduction='none').sum(-1)
        track = track+.5*(residual*anchor).sum()/anchor.sum().clamp_min(1)
    return dict(mask=seg,heat=heat,visibility=vis,track=track)
