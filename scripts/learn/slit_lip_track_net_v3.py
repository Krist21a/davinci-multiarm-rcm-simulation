"""Native six-class decoder and five bilateral material stations; coordinates never enter forward()."""
import torch
from torch import nn
from torch.nn import functional as F

from s1b_station_context_v2 import StationTracker
from slit_lip_track_net_v2 import gaussian_loss, sample_flow

STATIONS_V3 = (0,3,6,9,10)
SEMANTIC_WEIGHTS = (.025,12.,2.,2.,3.,2.5)
N = 3+2*len(STATIONS_V3)


class TrackerV3(StationTracker):
    def __init__(self):
        super().__init__()
        self.dense = nn.Conv2d(16,6+N,1)
        self.vis = nn.Linear(64,N)

    def forward(self,ref,cur,k):
        a = self.encode(ref)[-1]
        h,m,b = self.encode(cur)
        K = self.k(k/384).to(b.dtype)[:,:,None,None].expand(-1,-1,*b.shape[-2:])
        f = self.fuse(torch.cat((a,b,b-a,K),1))
        def up(x,skip):
            return torch.cat((F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip),1)
        y = self.dense(self.decode_high(up(self.decode_mid(up(f,m)),h)))
        return dict(mask=y[:,:6],heat=y[:,6:],visibility=self.vis(torch.cat((f.amax((2,3)),f.mean((2,3))),1)),
                    forward=self.flow(a,b),backward=self.flow(b,a))


def losses(pred,t):
    z = pred['mask'].float()
    mask = t['mask'].long()
    weights = z.new_tensor(SEMANTIC_WEIGHTS)
    total = weights[mask.clamp_max(5)].masked_fill(mask==255,0).sum().clamp_min(1)
    seg = F.cross_entropy(z,mask,ignore_index=255,weight=weights,reduction='sum')/total
    xy,ok = t['to_xy'].reshape(-1,14,2,2),t['anchor_ok'].reshape(-1,14,2)
    pts = torch.cat((t['points'],xy[:,STATIONS_V3].flatten(1,2)),1)
    visible = torch.cat((t['point_ok'],ok[:,STATIONS_V3].flatten(1,2)),1)
    track = 0.
    for key,src,dst in (('forward','from_xy','to_xy'),('backward','to_xy','from_xy')):
        step = sample_flow(pred[key],t[src],mask.shape[-2:])
        err = F.smooth_l1_loss(step,t[dst]-t[src],reduction='none').sum(-1)
        track += .5*(err*t['track_ok']).sum()/t['track_ok'].sum().clamp_min(1)
    return dict(mask=seg,heat=gaussian_loss(pred['heat'],pts,visible),
                visibility=F.binary_cross_entropy_with_logits(pred['visibility'].float(),visible.float()),track=track)
