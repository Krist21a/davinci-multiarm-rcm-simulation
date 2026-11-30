"""Paired optical residual U-Net with dense native-pixel heads and symmetric bank tracking."""
import torch
from torch import nn
import torch.nn.functional as F

from detector_v4_1 import Residual, conv, local_dsnt, tile
from slit_lip_track_net import sample_flow
from slit_lip_track_net_v3 import SEMANTIC_WEIGHTS

STATIONS_V4 = (0,2,4,6,8,10)
N = 3+2*len(STATIONS_V4)


def origin(logits,size):
    p = logits[:,0].detach().float().sigmoid()
    h,w = p.shape[-2:]
    peak = F.avg_pool2d(p[:,None],3,1,1).flatten(1).argmax(1)
    y = torch.arange(h,device=p.device)[None,:,None]
    x = torch.arange(w,device=p.device)[None,None,:]
    m = p.pow(4)*((y-(peak//w)[:,None,None]).abs()<=7)*((x-(peak%w)[:,None,None]).abs()<=7)
    xy = torch.stack(((m*x).sum((1,2)),(m*y).sum((1,2))),1)/m.sum((1,2))[:,None].clamp_min(1e-12)
    return ((xy+.5)*8-size/2).round().long().clamp(0,384-size)


def corr(a,b):
    a,b = F.normalize(a,dim=1,eps=1e-4),F.normalize(b,dim=1,eps=1e-4)
    h,w = a.shape[-2:]
    pad = F.pad(b,(1,1,1,1))
    return torch.cat([(a*pad[:,:,y:y+h,x:x+w]).sum(1,keepdim=True) for y in range(3) for x in range(3)],1)


class TrackerV4(nn.Module):
    def __init__(self,view):
        super().__init__()
        self.size = {'main':96,'hd':128}[view]
        self.loc = nn.Sequential(nn.PixelUnshuffle(8),conv(256,32,1),Residual(32),Residual(32),nn.Conv2d(32,1,1))
        self.stem = nn.Sequential(nn.PixelUnshuffle(4),conv(64,48,1),Residual(48))
        self.mid = nn.Sequential(conv(48,72,3,2),Residual(72))
        self.low = nn.Sequential(conv(72,96,3,2),Residual(96),Residual(96))
        self.intr = nn.Linear(4,8)
        self.fuse = nn.Sequential(conv(96*2+9+8,96,1),Residual(96))
        self.up1 = nn.Sequential(conv(96+72*2+9,72,1),Residual(72))
        self.up2 = nn.Sequential(conv(72+48*2,64,1),Residual(64))
        self.head = nn.Sequential(nn.Conv2d(64,(6+N)*16,1),nn.PixelShuffle(4))
        self.flow = nn.Sequential(nn.Conv2d(64,2*16,1),nn.PixelShuffle(4))
        self.vis = nn.Linear(96,N)

    def forward(self,ref,cur,k):
        if ref.shape!=cur.shape or tuple(cur.shape[1:])!=(4,384,384) or k.shape!=(len(cur),4):
            raise ValueError('native paired optical inputs and intrinsics required')
        pair = torch.cat((ref,cur))
        loc = self.loc(pair)
        offset = origin(loc,self.size)
        a = self.stem(tile(pair,offset,self.size).contiguous(memory_format=torch.channels_last))
        b = self.mid(a)
        c = self.low(b)
        # First half is anchored in the reference, second half in the current image.
        def swap(x):
            return torch.cat(x.chunk(2)[::-1])
        K = self.intr(k/384).to(c.dtype).repeat(2,1)[:,:,None,None].expand(-1,-1,*c.shape[-2:])
        f = self.fuse(torch.cat((c,swap(c)-c,corr(c,swap(c)),K),1))
        d = self.up1(torch.cat((F.interpolate(f,scale_factor=2,mode='nearest'),b,swap(b)-b,corr(b,swap(b))),1))
        u = self.up2(torch.cat((F.interpolate(d,scale_factor=2,mode='nearest'),a,swap(a)-a),1))
        logits = self.head(u.chunk(2)[1])
        flow = self.flow(u).float()+(swap(offset)-offset)[:,:,None,None]
        return dict(loc=loc,origin=offset,mask=logits[:,:6],heat=logits[:,6:],visibility=self.vis(f.chunk(2)[1].amax((2,3))),
                    forward=flow.chunk(2)[0],backward=flow.chunk(2)[1])

    def predict_full(self,ref,cur,k):
        out = self(ref,cur,k)
        if len(cur)!=1:
            raise ValueError('one sensor pair for reading')
        pred = {'visibility':out['visibility']}
        for name in ('mask','heat','forward','backward'):
            x,y = out['origin'][0 if name=='forward' else 1].tolist()
            local = out[name]
            full = local.new_full((1,local.shape[1],384,384),-100. if name in ('mask','heat') else float('nan'))
            if name=='mask':
                full[:,0] = 0.
            full[:,:,y:y+self.size,x:x+self.size] = local
            pred[name] = full
        return pred


def objective(pred,mask,xy,refxy,ok,refok,coarse):
    o0,ot = pred['origin'].chunk(2)
    size = pred['heat'].shape[-1]
    # The locator sees all native sensor pixels, including absent and off-tile banks.
    loc = pred['loc'].float()
    a = F.binary_cross_entropy_with_logits(loc,coarse,pos_weight=loc.new_tensor(12.))
    z = pred['mask'].float()
    t = tile(mask[:,None],ot,size)[:,0].long()
    known = t!=255
    safe = t.masked_fill(~known,0)
    w = z.new_tensor(SEMANTIC_WEIGHTS)
    seg = F.cross_entropy(z,t,ignore_index=255,weight=w,reduction='sum')/(w[safe]*known).sum().clamp_min(1)
    one = F.one_hot(safe,6).permute(0,3,1,2)*known[:,None]
    prob = z.softmax(1)*known[:,None]
    dice = 1-((2*(prob*one).sum((0,2,3))+1)/((prob+one).sum((0,2,3))+1))[1:].mean()
    local = xy-ot[:,None]
    seen = ok&(local>=0).all(2)&(local<size).all(2)
    h = pred['heat'].float()
    axis = torch.arange(size,device=h.device)
    gx = torch.exp(-(axis-local[:,:,0,None]).square()/4.5)
    gy = torch.exp(-(axis-local[:,:,1,None]).square()/4.5)
    g = gy[:,:,:,None]*gx[:,:,None,:]*seen[:,:,None,None]
    p = h.sigmoid()
    pos = (g*(1-p).square()*F.softplus(-h)).sum()/g.sum().clamp_min(1)
    neg = (1-g).pow(4)*F.softplus(h)
    heat = pos+2*(neg*p.square()).mean()+.25*neg.flatten(2).amax(2).mean()
    predicted = local_dsnt(h,local.round().long().clamp(0,size-1))
    coord = (F.smooth_l1_loss(predicted,local,beta=.25,reduction='none')*seen[:,:,None]).sum()/(2*seen.sum()).clamp_min(1)
    # No correspondences across occlusion or outside the optically selected native tiles.
    oldloc,newloc = (refxy-o0[:,None])[:,3:],local[:,3:]
    track = seen[:,3:]&refok[:,3:]&(oldloc>=0).all(2)&(oldloc<size).all(2)
    displacement = xy[:,3:]-refxy[:,3:]
    loss = z.new_zeros(())
    for field,q,d in (('forward',oldloc,displacement),('backward',newloc,-displacement)):
        step = sample_flow(pred[field],q,(size,size))
        loss += .5*(F.smooth_l1_loss(step,d,reduction='none')*track[:,:,None]).sum()/(2*track.sum()).clamp_min(1)
    return a+seg+dice+heat+coord+.5*F.binary_cross_entropy_with_logits(pred['visibility'].float(),seen.float())+.35*loss
