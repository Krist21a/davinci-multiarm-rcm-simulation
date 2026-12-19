"""Two co-timed fields estimate the change in separation, never absolute support or grip."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('vision','learn')]
import phase4_jaw_origin as jaw
from phase4_jaw_origin import require,fingerprint
import phase4_shaft_motion as shaft
from phase4_shaft_range import RADII
from phase4_left_motion import direction

METHODS = ('jaw_texture','wide_texture','wide_outline','agreement')
FIELDS = ('rgb','depth','valid')
RADIUS = RADII[-1]


def estimate(j0,j1,wide):
    # Inward-positive along each instrument's own side. Signed sum is invariant to
    # common translation of both jaws. No imputation from a commanded motion.
    left = None if j0 is None or j1 is None else j1-j0
    def pair(x,y):
        require(all(t is None or (type(t) in (int,float) and np.isfinite(t)) for t in (x,y)))
        mm = None if x is None or y is None else x+y
        return dict(sides=[x,y],mm=mm,state=direction(mm))
    def reading(side,name):
        return wide[side][name]['mm']
    rows = dict(jaw_texture=pair(left,reading('right','texture')))
    for method in ('texture','outline'):
        rows['wide_'+method] = pair(*(reading(side,method) for side in shaft.SIDES))
    values = [r['mm'] for r in rows.values()]
    states = {r['state'] for r in rows.values()}
    bounds = None if None in values else [min(values),max(values)]
    same = bounds is not None and len(states)==1
    rows['agreement'] = dict(mm=float(np.median(values)) if same else None,
                             state=next(iter(states)) if same else 'unresolved',bounds=bounds)
    return rows


def evaluate(raw):
    n = (len(raw.files)-5)//6
    require(2<=n<=5 and raw.files==['axis','stations',*['ref_'+x for x in FIELDS],
              *[f'{k}_{i}_{x}' for i in range(n) for k in ('hd','wide') for x in FIELDS]])
    u,stations = raw['axis'],raw['stations']
    require(u.shape==(3,) and u.dtype==np.float64 and abs(np.linalg.norm(u)-1.)<1.e-6)
    def frame(name):
        return tuple(raw[name+'_'+x] for x in FIELDS)
    loaded = frame('ref')
    ids = [jaw.inspect(loaded,stations)]
    measurements = []
    for i in range(n):
        hd,wide = [frame(k+'_'+str(i)) for k in ('hd','wide')]
        jaw.bank.validate(hd)
        ids.extend([fingerprint(hd),fingerprint(wide)])
        require(len(set(ids))==len(ids))
        start = perf_counter_ns()
        reading = jaw.register(loaded,hd,stations,u)
        left = None if reading is None else reading['mm']
        parts = shaft.components(wide)
        if i==0:
            first,j0 = parts,left
            continue
        with patch.object(shaft,'RADIUS',RADIUS):
            motion = shaft.compare(first,parts,u)
        results = estimate(j0,left,motion)
        ms = (perf_counter_ns()-start)*1.e-6
        # Lose either wide side, and lose either HD jaw anchor. Agreement must abstain.
        for j in range(2):
            masked = dict(motion)
            masked[shaft.SIDES[j]] = {k:dict(mm=None) for k in ('texture','outline')}
            require(estimate(j0,left,masked)['agreement']['state']=='unresolved')
        for a,b in ((None,left),(j0,None)):
            missing = estimate(a,b,motion)
            require(all(missing[k]['state']=='unresolved' for k in ('jaw_texture','agreement')))
        measurements.append(dict(results=results,ms=ms,missing=4))
    return dict(images=ids,observations=measurements,authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
