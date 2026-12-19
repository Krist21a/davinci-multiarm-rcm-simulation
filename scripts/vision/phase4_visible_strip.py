"""Measured sheet strip between a side wall and the grasper. Optical hypotheses only."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_jaw_origin as jaw
from phase4_jaw_origin import require,local,K,project,summarize,offsets

MODES = ('translation','fraction','perspective')
WIDTHS = ('transverse','chord')
METHODS = tuple(m+'_'+w for m in MODES for w in WIDTHS)
FIELDS = ('rgb','depth','valid','stations')
# Search both directions, without assuming that the old ray is still on the face.
T = np.arange(-64,65,dtype=float)
CROSS = np.arange(-2,3,dtype=float)


def bounds(label,valid):
    """Require a unique wall, uninterrupted face and jaw interval on the same sightline."""
    require(label.shape==valid.shape==T.shape)
    start = np.flatnonzero((label[:-1]==2)&(label[1:]==1))+1
    stop = np.flatnonzero((label[:-1]==1)&(label[1:]==3))+1
    spans = []
    for a in start:
        for b in stop:
            if (a>=3 and b+3<=len(T) and b-a>=8 and np.all(label[a-3:a]==2)
                    and np.all(label[a:b]==1) and np.all(label[b:b+3]==3)
                    and np.all(valid[a-3:b+3])):
                spans.append((T[a]-.5,T[b]-.5))
    return spans[0] if len(spans)==1 else None


def section(frame,centre,tangent):
    rgb,z,ok = frame
    normal = np.array([-tangent[1],tangent[0]])
    uv = centre+T[None,:,None]*tangent+CROSS[:,None,None]*normal
    xy = np.rint(uv).astype(int)
    if (xy<0).any() or (xy>=np.array(z.shape[::-1])).any():
        return None
    x,y = xy.transpose(2,0,1)
    patch = rgb[y,x]
    labels = np.select([local.face(patch),local.wall(patch),local.metal(patch)],[1,2,3])
    intervals = [bounds(label,mask) for label,mask in zip(labels,ok[y,x],strict=True)]
    mid = intervals[len(CROSS)//2]
    values = [v for v in intervals if v is not None]
    if mid is None or len(values)<3:
        return None
    # Two native pixels on either side test continuity. Use the centre pair for correspondence.
    if np.max(np.abs(np.median(values,axis=0)-mid))>1.5*jaw.SCALE:
        return None
    a,b = map(float,mid)
    return dict(start=a,end=b,support=len(values))


def plane(frame,centre,tangent,span):
    """Perspective correction from the local face, with no depth from metal or wall."""
    a,b = span['start'],span['end']
    samples = []
    for ratio in (.25,.75):
        pos = centre+tangent*(a+(b-a)*ratio)
        p = local.lift(frame[:2],pos,K)
        if p is None:
            return None
        samples.append(float(1./p[2]))
    # Fit inverse depth to the two interior estimates, not to the boundary pixels.
    inv = np.array([[1.5,-.5],[-.5,1.5]])@samples
    if not np.isfinite(inv).all() or min(inv)<=1./.30:
        return None
    return 1./inv


def transfer(t,reference,now):
    """Convert an image fraction to segment fraction, then back to the new image."""
    a,b = reference
    c,d = now
    require(0.<t<1. and np.isfinite([a,b,c,d]).all() and min(a,b,c,d)>0.)
    return float((t*a*d)/((1.-t)*b*c+t*a*d))


def targets(first,view,x,flow,v):
    p = project(x)
    q = p+flow
    out = dict(translation=q)
    dp = project(x+.001*v)-p
    if np.linalg.norm(dp)<1.:
        return out,None
    tangent = dp/np.linalg.norm(dp)
    a,b = [section(frame,c,tangent) for frame,c in ((first,p),(view,q))]
    if not a or not b or not a['start']<0.<a['end']:
        return out,None
    t = -a['start']/(a['end']-a['start'])
    def point(ratio):
        return q+(b['start']+ratio*(b['end']-b['start']))*tangent
    out['fraction'] = point(t)
    near = plane(first,p,tangent,a)
    here = plane(view,q,tangent,b)
    ratio = None
    if near is not None and here is not None:
        ratio = transfer(t,near,here)
        out['perspective'] = point(ratio)
    return out,dict(before=a,after=b,ratio=t,corrected=ratio)


def estimate(first,view,anchor,current,u,v):
    # The guess comes only from the loaded optical station and the actual matched jaw contour.
    match = jaw.register(first,view,anchor,u)
    ref = np.zeros_like(anchor)
    pts = {k:np.zeros_like(anchor) for k in MODES}
    strips = [None]*4
    if match is not None:
        valid = (jaw.depth_support(first,anchor[:,0]) & jaw.depth_support(first,anchor[:,1])
                 & jaw.depth_support(view,current[:,1]))
        for i in np.flatnonzero(valid):
            x = anchor[i,0]
            start = local.lift(first[:2],project(x),K)
            if start is None:
                continue
            ref[i] = start,anchor[i,1]
            rays,strips[i] = targets(first,view,x,np.asarray(match['flow']),v)
            for mode,p in rays.items():
                lifted = local.lift(view[:2],p,K)
                if lifted is not None:
                    pts[mode][i] = lifted,current[i,1]
    methods = {}
    for mode,now in pts.items():
        for width,sample in offsets(ref,now,u).items():
            methods[mode+'_'+width] = summarize(sample)
    return dict(match=match,methods=methods,strips=strips)


def evaluate(raw):
    n = (len(raw.files)-1)//len(FIELDS)
    require(2<=n<=24 and raw.files==['axes']+[f'{k}_{i}' for i in range(n) for k in FIELDS])
    axes = raw['axes']
    require(axes.shape==(2,3) and axes.dtype==np.float64 and np.isfinite(axes).all()
            and np.allclose(axes@axes.T,np.eye(2),rtol=0.,atol=1.e-6))
    ids,outputs = [],[]
    for i in range(n):
        rgb,z,valid,stations = [raw[f'{k}_{i}'] for k in FIELDS]
        frame = rgb,z,valid
        digest = jaw.inspect(frame,stations)
        require(digest not in ids)
        ids.append(digest)
        if i==0:
            first,anchor = frame,stations
            continue
        # Do not allow the current outer detector to leak into the measurement.
        require(not stations[:,0].any())
        start = perf_counter_ns()
        result = estimate(first,frame,anchor,stations,*axes)
        result['ms'] = (perf_counter_ns()-start)*1.e-6
        for left,right in ((first,frame),(frame,first)):
            broken = left[0],np.zeros_like(left[1]),np.zeros_like(left[2])
            a,b = (broken,right) if left is first else (right,broken)
            missing = estimate(a,b,anchor,stations,*axes)
            require(not missing['match'] and all(m['action']=='missing' for m in missing['methods'].values()))
        outputs.append(result)
    return dict(images=ids,outputs=outputs,negatives=2*(n-1),authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
