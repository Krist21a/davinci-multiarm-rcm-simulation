"""Pair-only optical measurements. No actions, labels, actuator inputs or history selection."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_inner_surface as depth
import phase4_visible_strip as strip
from phase4_inner_surface import jaw,require

METHODS = (*depth.METHODS,'jaw_axis','fraction_transverse')


def process(a,b,anchor,current,axes,half):
    u,v = axes
    shift = np.cross(u,v)*(.001*half)
    require(shift[2]>0.)
    first = depth.lift(a,anchor,shift)
    now = depth.lift(b,current,shift)
    result = depth.measure(first,now,u)
    masked = current.copy()
    masked[:,0] = 0.
    values,hit = jaw.estimate(a,b,anchor,masked,u)
    result['jaw_axis'] = jaw.summarize(values['transverse'])
    face = strip.estimate(a,b,anchor,masked,u,v)
    require(face['match']==hit)
    result['fraction_transverse'] = face['methods']['fraction_transverse']
    return result


def evaluate(raw):
    require(raw.files==['axes','half']+[f'{k}_{i}' for i in (0,1) for k in jaw.FIELDS])
    axes,half = raw['axes'],float(raw['half'])
    require(axes.shape==(2,3) and axes.dtype==np.float64 and np.isfinite(axes).all()
            and np.allclose(axes@axes.T,np.eye(2),rtol=0.,atol=1.e-6) and .15<half<.45)
    items = [tuple(raw[f'{k}_{i}'] for k in jaw.FIELDS) for i in (0,1)]
    ids = [jaw.inspect(p[:3],p[3]) for p in items]
    require(ids[0]!=ids[1])
    a,b = (p[:3] for p in items)
    pts = items[0][3],items[1][3]
    t = perf_counter_ns()
    result = process(a,b,*pts,axes,half)
    ms = (perf_counter_ns()-t)*1.e-6
    for i,frame in enumerate((a,b)):
        pair = [a,b]
        pair[i] = frame[0],np.zeros_like(frame[1]),np.zeros_like(frame[2])
        missing = process(*pair,*pts,axes,half)
        require(tuple(missing)==METHODS and all(x['action']=='missing' for x in missing.values()))
    return dict(images=ids,methods=result,ms=ms,negatives=2,authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
