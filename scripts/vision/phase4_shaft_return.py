"""Causal image-only assessment of a single lateral instrument's excursion and return."""
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('vision','learn')]
import phase4_shaft_reader as original
from phase4_shaft_reader import eye

PAIRS = original.PAIRS+((2,4),)
UNKNOWN = 'unresolved'


def classify(frames,pairs):
    """Motion and relative return only. Never estimate grip, tension or permission."""
    n = len(frames)
    eye.require(3<=n<=5 and len(set(frames))==n and all(type(k) is str and len(k)==64 for k in frames))
    need = [p for p in PAIRS if p[1]<n]
    eye.require([(p['i'],p['j']) for p in pairs]==need)
    rows = {k:p['result'] for k,p in zip(need,pairs,strict=True)}
    rejected = dict(side=None,state=UNKNOWN,progress=None)
    if any(r['agreement']['state']!='quiet' for r in rows[0,1].values()):
        return rejected
    inward = [s for s,v in rows[1,2].items() if v['agreement']['state']=='inward']
    if len(inward)!=1:
        return rejected
    side = inward[0]
    other = eye.SIDES[1-eye.SIDES.index(side)]
    if any(v[other]['agreement']['state']!='quiet' for v in rows.values()):
        return rejected
    scales = {m:rows[1,2][side][m]['mm'] for m in eye.METHODS[:-1]}
    if any(eye.direction(a)!='inward' for a in scales.values()):
        return rejected
    if n==3:
        return dict(side=side,state='displaced',progress=[0.]*4)
    # Compare the latest image to both optical anchors. Retain both estimates per feature.
    progress = []
    a,b = [rows[i,n-1][side] for i in (1,2)]
    for method,baseline in scales.items():
        residual,reverse = a[method]['mm'],b[method]['mm']
        if residual is None or reverse is None or not np.isfinite([residual,reverse]).all():
            return rejected
        progress.extend([1.-residual/baseline,-reverse/baseline])
    lo,hi = min(progress),max(progress)
    state = UNKNOWN
    if .25<lo and hi<.75:
        state = 'partial'
    elif (.75<lo and hi<1.25 and a['agreement']['state']=='quiet'
          and b['agreement']['state']=='outward'):
        state = 'returned'
    elif -.25<lo and hi<.25 and a['agreement']['state']=='inward' and b['agreement']['state']=='quiet':
        state = 'displaced'
    return dict(side=side,state=state,progress=progress)


def evaluate(raw):
    with patch.object(original,'PAIRS',PAIRS):
        result = original.evaluate(raw)
    digests = [r['digest'] for r in result['images']]
    result['assessments'] = [classify(digests[:n],[p for p in result['pairs'] if p['j']<n])
                             for n in range(3,len(digests)+1)]
    return result


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
