"""Optical-only scale consistency. Keep original geometry, depth samples and vetoes."""
from unittest.mock import patch

import numpy as np

# A symmetric scale-space neighbourhood on the calibrated 512 px sensor.
SCALES = (.875,.9375,1.,1.0625,1.125)
NATIVE = 2
CENTRE = 255.5
SIDE = 128
LAYERS = ('mask','heat','forward','backward')


def coordinates(origin,scale):
    """A projected camera ray x maps to centre + scale * (x - centre)."""
    origin = np.asarray(origin)
    if (origin.shape!=(2,) or origin.dtype.kind not in 'iu' or scale not in SCALES
            or np.any((origin<0)|(origin>512-SIDE))):
        raise ValueError('invalid calibrated window')
    grid = np.arange(SIDE,dtype=float)[:,None]
    corner = np.rint(192.+scale*(origin-192.)).astype(np.int64)
    sample = CENTRE+(corner+grid-CENTRE)/scale
    aligned = CENTRE+scale*(origin+grid-CENTRE)-corner
    if sample.min()<0. or sample.max()>511. or corner.min()<0 or corner.max()>512-SIDE:
        raise ValueError('window beyond observed field')
    return corner,sample,aligned


def lookup(tensor,axes,mode):
    import torch
    import torch.nn.functional as F
    h,w = tensor.shape[-2:]
    xy = torch.as_tensor(axes,dtype=torch.float32,device=tensor.device)
    y,x = torch.meshgrid(xy[:,1],xy[:,0],indexing='ij')
    grid = torch.stack((2.*x/(w-1)-1.,2.*y/(h-1)-1.),-1)
    return F.grid_sample(tensor.float(),grid[None].expand(len(tensor),-1,-1,-1),
                         mode=mode,align_corners=True,padding_mode='zeros')


def estimate(model,run,reference,current,k,native,scale):
    """Use RGB interpolation for the detector, never interpolate depth across silhouettes."""
    import torch
    if (reference.shape!=(1,4,512,512) or current.shape!=reference.shape or
            not torch.equal(reference,current) or not torch.equal(native['origin'][0],native['origin'][1])
            or k.shape!=(1,4) or not bool((k[0,2:]==CENTRE).all())):
        raise ValueError('not a single intact self-pair')
    if scale==1.:
        return native
    origin = native['origin']
    corner,sample,aligned = coordinates(origin[0].cpu().numpy(),scale)
    anchor = torch.as_tensor(corner,device=origin.device).expand_as(origin)
    def fixed(_,size):
        if size!=SIDE:
            raise ValueError('changed tile')
        return anchor
    def tile(pair,offset,size):
        if offset is not anchor or size!=SIDE:
            raise ValueError('unbound tile')
        rgb = lookup(pair[:,:3],sample,'bilinear')
        depth = lookup(pair[:,3:],sample,'nearest')
        return torch.cat((rgb,depth),1)
    calibrated = k.clone()
    calibrated[:,:2] *= scale
    with patch.multiple(model,origin=fixed,tile=tile):
        p = run(reference,current,calibrated)
    if not torch.equal(p['origin'],anchor):
        raise ValueError('changed crop origin')
    available = (aligned>=0.) & (aligned<=SIDE-1)
    valid = torch.as_tensor(available[:,1,None]&available[None,:,0],device=k.device)
    out = dict(native,visibility=p['visibility'])
    for name in LAYERS:
        value = lookup(p[name],aligned,'bilinear')
        if name in ('forward','backward'):
            value = value/scale
        # Do not extrapolate logits to any ray outside this view.
        out[name] = torch.where(valid,value,native[name])
    return out


def pool(rows):
    import torch
    if len(rows)!=len(SCALES) or not all(torch.equal(r['origin'],rows[NATIVE]['origin']) for r in rows):
        raise ValueError('unregistered predictions')
    output = dict(rows[NATIVE])
    for field in (*LAYERS,'visibility'):
        output[field] = torch.stack([r[field] for r in rows]).mean(0)
    return output
