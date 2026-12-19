"""Isolated, passive processor for an ordered sequence of fixed wide frames."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('vision','learn')]
import phase4_shaft_motion as eye
from phase4_narrow_observer import fingerprint

PAIRS = ((0,1),(1,2),(2,3),(3,4),(1,3),(1,4))


def matches(first,last,u):
    begin = perf_counter_ns()
    result = eye.compare(first,last,u)
    elapsed = (perf_counter_ns()-begin)*1.e-6
    missing = [None,None]
    for source,target in ((first,missing),(missing,last)):
        check = eye.compare(source,target,u)
        eye.require(all(row['state']=='unresolved' for v in check.values() for row in v.values()))
    return dict(result=result,read_ms=elapsed,missing=2)


def evaluate(raw):
    count = (len(raw.files)-1)//3
    eye.require(1<=count<=5 and raw.files==['axis']+[f'{name}_{i}' for i in range(count)
                                                   for name in ('rgb','depth','valid')])
    u = raw['axis']
    seen,images,pairs = [],[],[]
    for i in range(count):
        p = tuple(raw[f'{name}_{i}'] for name in ('rgb','depth','valid'))
        digest = fingerprint(p)
        eye.require(digest not in [r['digest'] for r in images])
        start = perf_counter_ns()
        x = eye.components(p)
        ms = (perf_counter_ns()-start)*1.e-6
        seen.append(x)
        images.append(dict(digest=digest,component_ms=ms,
                           boxes=[dict(box=v['box'],depth=v['depth']) if v else None for v in x]))
        for j,k in PAIRS:
            if i==k:
                pairs.append(dict(i=j,j=k,**matches(seen[j],x,u)))
    return dict(images=images,pairs=sorted(pairs,key=lambda r:PAIRS.index((r['i'],r['j']))))


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
