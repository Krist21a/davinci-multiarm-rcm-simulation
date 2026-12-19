"""Image-only capture range test for the right instrument. No actuator or pose inputs."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]
from phase4_shaft_return import PAIRS,eye
from phase4_narrow_observer import fingerprint

RADII = (9,24)
OFFSETS = tuple(range(-18,19,3))


def translation(item,dx):
    """Shift extracted features with zero padding. Never wrap or alter the original image."""
    if item is None:
        return None
    eye.require(type(dx) is int and dx in OFFSETS)
    def move(a):
        b = np.zeros_like(a)
        if dx>=0:
            b[:,dx:] = a[:,:a.shape[1]-dx]
        else:
            b[:,:dx] = a[:,-dx:]
        return b
    x,y,t,v = item['box']
    if min(x+dx,item['mask'].shape[1]-t-dx,y,item['mask'].shape[0]-v)<=max(RADII):
        return None
    return dict(mask=move(item['mask']),gray=move(item['gray']),depth=item['depth'],
                box=[x+dx,y,t+dx,v])


def estimate(a,b,axis):
    before = perf_counter_ns()
    p = eye.pair(a,b,axis,1)['texture']
    return dict(p,ms=(perf_counter_ns()-before)*1.e-6)


def compare(frames,axis):
    eye.require(len(frames)==5 and eye.RADIUS==RADII[0])
    ids = [fingerprint(f) for f in frames]
    eye.require(len(set(ids))==5)
    answer = {}
    for radius in RADII:
        with patch.object(eye,'RADIUS',radius):
            parts = [eye.components(f)[1] for f in frames]
            real = [dict(i=i,j=j,reading=estimate(parts[i],parts[j],axis)) for i,j in PAIRS]
            shifted,negatives = [],[]
            a,b = parts[:2]
            eye.require(a is not None and b is not None)
            for dx in OFFSETS:
                item = translation(b,dx)
                shifted.append(dict(dx=dx,reading=estimate(a,item,axis)))
            for first,last in ((a,None),(None,b),(a,dict(b,gray=np.zeros_like(b['gray']))),
                               (dict(a,gray=np.zeros_like(a['gray'])),b)):
                negatives.append(estimate(first,last,axis))
            answer[str(radius)] = dict(real=real,shifted=shifted,negatives=negatives,
                                       depth_m=[p['depth'] if p else None for p in parts[:2]])
    return dict(images=ids,u=list(axis),results=answer)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        names = ('rgb','depth','valid')
        eye.require(raw.files==['axis']+[f'{k}_{i}' for i in range(5) for k in names])
        frames = [tuple(raw[f'{k}_{i}'] for k in names) for i in range(5)]
        print(json.dumps(compare(frames,raw['axis']),allow_nan=False))
