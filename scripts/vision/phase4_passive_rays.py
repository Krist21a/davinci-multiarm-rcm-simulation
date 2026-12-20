"""Passive only. Bound all native ray combinations without choosing by measured width."""
from itertools import permutations
from math import prod

import numpy as np

import phase4_post_common_ray as ray
from phase4_post_common_ray import length,points,require

CHANNELS = ('loaded','base','recent','base_rematched','recent_rematched')


def envelope(groups):
    """Exact extrema of the median and MAD on independent finite row sets."""
    rows = [np.asarray(g,float) for g in groups]
    require(len(rows) in (3,4) and all(x.ndim==1 and x.size and np.isfinite(x).all() for x in rows))
    low,high = [float(np.median([f(x) for x in rows])) for f in (np.min,np.max)]
    peak = 0.
    # At fixed middle order statistics the extrema can only increase the MAD.
    # For sorted a,b,c this is min(b-a,c-b). For a,b,c,d it is min(c-a,d-b)/2.
    for order in permutations(rows):
        a,z = order[0].min(),order[-1].max()
        b = order[1]
        if len(order)==3:
            widths = np.minimum(b-a,z-b)
        else:
            b,c = b[:,None],order[2][None,:]
            widths = np.where((a<=b)&(b<=c)&(c<=z),np.minimum(c-a,z-b)*.5,0.)
        peak = max(peak,float(widths.max()))
    return dict(low=low,high=high,max_mad=peak,passive=bool(high<=.12 and peak<=.15),
                normal=bool(low>=-.12 and high<=.12 and peak<=.15))


def bound(values):
    require(len(values) in (3,4) and all(len(x)>0 for x in values))
    result = {k:envelope([[y[j] for y in group] for group in values]) for j,k in enumerate(CHANNELS)}
    return dict(limits=result,combinations=prod(map(len,values)),passive=all(x['passive'] for x in result.values()),
                normal=all(x['normal'] for x in result.values()),authority=False)


def observe(loaded,anchors,now,direct):
    """Use the full common tracker footprint in two fixed pre-cut views and one return."""
    require(len(anchors)==2)
    images = [x[0] for x in anchors]+[now]
    for f in images:
        ray.tracking.validate(f)
    ids = [ray.tracking.fingerprint(f) for f in images]
    require(len(set(ids))==3)
    refs = [loaded,*(x[1] for x in anchors)]
    rows = refs[-1]['measurement']['rows']
    out = dict(images=ids,rows=rows,counts=[],available=False,passive=False,normal=False,authority=False)
    if (len(rows) not in (3,4) or rows!=sorted(set(rows)) or not set(rows)<=set(range(4,8)) or
            any(not set(rows)<=set(v['measurement']['rows']) for v in refs)):
        return out
    xyz = [points(x) for x in refs]
    current = points(direct)
    groups,cells,chosen = [],[],[]
    for r in rows:
        i = r-4
        if any(np.min(x[i,:,2])<=0. for x in xyz) or current[i,1,2]<=0.:
            return out
        initial = length(*xyz[0][i])
        if initial is None:
            return out
        outer,inner = ([x[i,j] for x in xyz[1:]] for j in range(2))
        q = ray.probes(images,outer,inner,current[i,1],[[np.zeros(2)],[np.zeros(2)]])
        out['counts'].append(len(q))
        groups.append([[initial-length(np.asarray(v['point']),current[i,1]),*v['mm']] for v in q])
        cells.append({tuple(v['uv']) for v in q})
        if q:
            chosen.append(tuple(np.rint(ray.ray(np.asarray(q[0]['point'])))))
    if not all(groups):
        return out
    # The closest representatives must be distinct in both grids. Overlap of the
    # uncertainty regions remains in the worst case, including impossible duplicate hits.
    distinct = len(set(chosen))==len(rows)
    shared = sum(map(len,cells))-len(set.union(*cells))
    contours = all(a is not None and b is not None and np.linalg.norm(np.array(a)-b)<=1.
                   for v in refs for r in rows for a,b in [(v['points'][r-4],direct['points'][r-4])])
    result = bound(groups)
    return dict(out,distinct=distinct,chosen=[list(map(int,p)) for p in chosen],shared=shared,contours=contours,available=True,bounds=result,
                passive=bool(distinct and contours and result['passive']),
                disjoint_passive=bool(not shared and distinct and contours and result['passive']),
                normal=bool(distinct and contours and result['normal']))
