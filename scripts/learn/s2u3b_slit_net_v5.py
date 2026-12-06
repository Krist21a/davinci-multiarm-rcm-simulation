from slit_lip_track_net_v4 import TrackerV4, objective, corr, STATIONS_V4
import torch
import torch.nn.functional as F
from detector_v4_1 import tile


def origin(logits,size):
    p = logits[:,0].detach().float().sigmoid()
    h,w = p.shape[-2:]
    peak = F.avg_pool2d(p[:,None],3,1,1).flatten(1).argmax(1)
    y = torch.arange(h,device=p.device)[None,:,None]
    x = torch.arange(w,device=p.device)[None,None,:]
    m = p.pow(4)*((y-(peak//w)[:,None,None]).abs()<=7)*((x-(peak%w)[:,None,None]).abs()<=7)
    xy = torch.stack(((m*x).sum((1,2)),(m*y).sum((1,2))),1)/m.sum((1,2))[:,None].clamp_min(1e-12)
    return ((xy+.5)*8-size/2).round().long().clamp_min(0).minimum(torch.tensor([w*8-size,h*8-size],device=p.device))



class SlitLipTrackNetV5(TrackerV4):
    def forward(self,ref,cur,k):
        if ref.shape!=cur.shape or cur.ndim!=4 or tuple(cur.shape[1:])!=(4,384 if self.size==96 else 512,384 if self.size==96 else 512) or k.shape!=(len(cur),4): raise ValueError('registered RGB-D pair and intrinsics required')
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
            full = local.new_full((1,local.shape[1],*cur.shape[-2:]),-100. if name in ('mask','heat') else float('nan'))
            if name=='mask':
                full[:,0] = 0.
            full[:,:,y:y+self.size,x:x+self.size] = local
            pred[name] = full
        return pred

