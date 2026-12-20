"""Intersect a transported optical station with the visible surface along the measured normal."""
import numpy as np

import phase4_jaw_origin as jaw
from phase4_post_common_ray import (tracking,require,ray,project,endpoint,points,length)

MODES = ('fixed','inner')
LEVELS = np.linspace(-.75,.75,31)


def intersection(image,p,normal):
    """Choose the smallest surface residual, without access to a chord or support decision."""
    require(p.shape==normal.shape==(3,) and np.isfinite([p,normal]).all()
            and p[2]>.001 and abs(normal@normal-1.)<1.e-6)
    def sample(h):
        at = p+normal*(h*.001)
        actual = endpoint(image,project(at))
        if actual is None:
            return None
        return (float(1000.*(actual[2]-at[2])),actual)
    raw = [sample(h) for h in LEVELS]
    hits = []
    for h,s in zip(LEVELS,raw,strict=True):
        if s is not None:
            hits.append((abs(s[0]),float(h),s[1]))
    # Interpolate the ray parameter only across consecutive valid samples.
    # A missing value at the candidate itself must never be replaced by interpolated depth.
    for i,(a,b) in enumerate(zip(raw[:-1],raw[1:],strict=True)):
        if a and b and a[0]*b[0]<0.:
            h = LEVELS[i]+(LEVELS[i+1]-LEVELS[i])*a[0]/(a[0]-b[0])
            v = sample(h)
            if v:
                hits.append((abs(v[0]),float(h),v[1]))
    if not hits:
        return None
    err,h,x = min(hits,key=lambda s:(s[0],abs(s[1])))
    possible = [v for e,t,v in hits if e<=.12]
    if not possible:
        return None
    spread = max(float(np.linalg.norm(ray(q)-ray(x))) for q in possible)
    return dict(xyz=x.tolist(),normal_mm=h,residual_mm=err,spread_px=spread,
                supported=len(possible),unique=spread<=1.)


def align(old,now,base,delta,n):
    direct = intersection(now,base+delta,n)
    rec = dict(forward=direct,inverse=None,accepted=False)
    if not direct:
        return rec
    point = np.asarray(direct['xyz'])
    inverse = intersection(old,point-delta,n)
    if not inverse:
        return rec
    back = np.asarray(inverse['xyz'])
    mm = float(np.linalg.norm(base-back)*1000.)
    pixels = float(np.linalg.norm(ray(base)-ray(back)))
    return dict(forward=direct,inverse=inverse,cycle_mm=mm,cycle_px=pixels,
                accepted=bool(direct['unique'] and inverse['unique'] and mm<=.12 and pixels<=1.))


def reduce_rows(stations):
    valid = [s for s in stations if s['match']['accepted'] and s['mm'] is not None]
    rows = [s['row'] for s in valid]
    available = len(rows)==len(stations) and len(rows)>=3
    if not available:
        return dict(rows=rows,distinct=False,mm=None,mad=None,normal=False)
    cells = [tuple(np.rint(ray(np.asarray(s['match']['forward']['xyz'])))) for s in valid]
    distinct = len(set(cells))==len(rows)
    mm = np.array([s['mm'] for s in valid])
    median = np.median(mm,axis=0)
    mad = np.median(abs(mm-median),axis=0)
    return dict(rows=rows,distinct=distinct,mm=median.tolist(),mad=mad.tolist(),
                normal=bool(distinct and (abs(median)<=.12).all() and (mad<=.15).all()))


def estimate(anchors,now,direct,u,v):
    n = np.cross(u,v)
    basis = np.asarray([u,v,n])
    require(np.allclose(basis@basis.T,np.eye(3),atol=1.e-6,rtol=0.) and len(anchors)==2)
    for frame in (*(a for a,_ in anchors),now):
        tracking.validate(frame)
    ids = [tracking.fingerprint(f) for f in (*(a for a,_ in anchors),now)]
    require(len(set(ids))==3)
    rows = anchors[-1][1]['measurement']['rows']
    require(len(rows)>=3 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8))
            and set(rows)<=set(anchors[0][1]['measurement']['rows']))
    start = [points(a) for _,a in anchors]
    current = points(direct)[:,1]
    observations = {}
    for j,name in enumerate(('loaded','arrival')):
        ref = start[j]
        old = anchors[j][0]
        motion = jaw.register(old,now,ref,u)
        tests = {}
        if motion is not None:
            for mode in MODES:
                stations = []
                for r in rows:
                    i = r-4
                    outer,inner = ref[i]
                    require(outer[2]>0. and inner[2]>0.)
                    record = dict(row=r,mm=None,match=dict(accepted=False))
                    if current[i,2]>0.:
                        along = 0. if mode=='fixed' else float((current[i]-inner)@v)
                        delta = .001*motion['mm']*u+along*v
                        result = align(old,now,outer,delta,n)
                        record.update(match=result,along_mm=1000.*along)
                        if result['forward']:
                            y = np.array(result['forward']['xyz'])
                            widths = [length(*a[i]) for a in start]
                            size = length(y,current[i])
                            if None not in (size,*widths):
                                record['mm'] = [w-size for w in widths]
                    stations.append(record)
                tests[mode] = dict(stations=stations,summary=reduce_rows(stations))
        observations[name] = dict(motion=motion,tests=tests)
    return dict(images=ids,rows=rows,references=observations,authority=False)
