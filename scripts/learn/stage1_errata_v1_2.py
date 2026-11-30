"""Protocol pins and pure numeric helpers shared by the two offline errata studies."""
from pathlib import Path

import numpy as np

import stage1_amendment_io as io
from stage1_amendment_io import ROOT, data, read, sources, write

SIGNED = 'a42b87c179ac7181b66b8dba1887591974e8ce53b26b5b4b8a9534ff0283439e'
WEIGHTS_V3 = '82735ec1509a1a73a37b9d4db6d346c8dc13b140eda999feba81583501207b85'


def bind(split):
    io.bind(split)
    spec = read(data.checked(data.PROTOCOL_PATH.with_name('markerless_stage1_v1_2.json'),SIGNED))
    pins = spec['predecessors']
    for k,path in pins.items():
        if k.endswith('_path'):
            data.checked(data.REPO/path,pins[k[:-5]+'_sha256'])
    return spec


def check(reg):
    if reg['amendment_sha256']!=SIGNED:
        raise ValueError('v1.2 registration required')
    for name,h in reg['source_sha256'].items():
        data.checked(io.HERE/name,h)


def conformal(values):
    x = sorted(map(float,values))
    if any(not np.isfinite(v) or v<0 for v in x):
        raise ValueError('finite nonnegative trajectory maxima required')
    n = len(x)
    k = (95*(n+1)+99)//100
    return dict(alpha=.05,n=n,k=k,status='calibrated' if k<=n else 'ABSTAIN',
                radius_m=x[k-1] if k<=n else None)


def local_peaks(logits):
    """Subpixel expectation over the actual 5x5 neighbourhood, without edge padding."""
    import torch
    heat = logits.detach().float()
    n,h,w = heat.shape
    index = heat.flatten(1).argmax(1)
    cy,cx = index//w,index%w
    off = torch.arange(-2,3,device=heat.device)
    dy,dx = torch.meshgrid(off,off,indexing='ij')
    y,x = cy[:,None]+dy.flatten(),cx[:,None]+dx.flatten()
    valid = (y>=0)&(y<h)&(x>=0)&(x<w)
    patch = heat[torch.arange(n,device=heat.device)[:,None],y.clamp(0,h-1),x.clamp(0,w-1)]
    prob = patch.masked_fill(~valid,-torch.inf).softmax(1)
    return torch.stack(((prob*x).sum(1),(prob*y).sum(1)),1).cpu().numpy()
