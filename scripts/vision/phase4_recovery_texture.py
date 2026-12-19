"""Wide metal texture from the locked park and from each previous exposure. Images only."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]
from phase4_shaft_range import eye,fingerprint,RADII


def pairs(n):
    eye.require(type(n) is int and 2<=n<=5)
    return [(i,j) for j in range(1,n) for i in sorted({0,j-1})]


def measure(a,b,u):
    start = perf_counter_ns()
    result = [eye.pair(x,y,u,k)['texture'] for k,(x,y) in enumerate(zip(a,b,strict=True))]
    return dict(readings=result,ms=(perf_counter_ns()-start)*1.e-6)


def observe(frames,u):
    links = pairs(len(frames))
    ids = [fingerprint(f) for f in frames]
    eye.require(eye.RADIUS==9 and len(set(ids))==len(ids))
    rows = {}
    for radius in RADII:
        with patch.object(eye,'RADIUS',radius):
            parts = [eye.components(frame) for frame in frames]
            attempts = [dict(i=i,j=j,**measure(parts[i],parts[j],u)) for i,j in links]
            blank = [None if part is None else dict(part,gray=np.zeros_like(part['gray'])) for part in parts[0]]
            controls = [measure(a,b,u) for a,b in ((blank,parts[1]),(parts[1],blank),
                                                     ([None,None],parts[1]),(parts[1],[None,None]))]
            rows[str(radius)] = dict(pairs=attempts,controls=controls)
    return dict(images=ids,u=list(u),results=rows)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        n = (len(raw.files)-1)//3
        names = ('rgb','depth','valid')
        eye.require(raw.files==['axis']+[f'{k}_{i}' for i in range(n) for k in names])
        data = [tuple(raw[f'{k}_{i}'] for k in names) for i in range(n)]
        print(json.dumps(observe(data,raw['axis']),allow_nan=False))
