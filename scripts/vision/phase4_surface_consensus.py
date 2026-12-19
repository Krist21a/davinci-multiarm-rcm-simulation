"""Causal native-surface corroboration. No current flow, decisions, arm state or cut labels."""
from itertools import combinations

import numpy as np

from phase4_open_contour import tracking,values,require,supports,ray

COLS = (0,2)


def points(item):
    return values(item)[:,COLS]


def agreed(a,b,rows):
    """Keep the original one-pixel HD identity limit, including uniqueness on each column."""
    for j in range(2):
        cells = [set(),set()]
        for r in rows:
            p,q = a[r-4,j],b[r-4,j]
            if min(p[2],q[2])<=0. or np.linalg.norm(ray(p)-ray(q))>1.:
                return False
            for used,x in zip(cells,(p,q),strict=True):
                key = tuple(np.rint(ray(x)))
                if key in used:
                    return False
                used.add(key)
    return True


def sample(image,xyz,delta,axis,rows):
    """Shifts specify only the ray. Require a new native front-face fit at every endpoint."""
    out = np.zeros_like(xyz)
    for r in rows:
        for j in range(2):
            point = xyz[r-4,j]
            guess = point+.001*delta[j]*axis
            if min(point[2],guess[2])<=0.:
                continue
            current = tracking.local.lift(image[:2],tracking.project(guess),tracking.K)
            if current is not None:
                out[r-4,j] = current
    return out


def fits(m,rows):
    return m['action']=='in_band' and m['rows']==rows and len(rows)>=3


def compare(base,anchors,now,axis):
    """Keep both temporal anchors and both search radii. No reference or row selection by fit."""
    require(len(anchors)==2)
    u = tracking.unit(np.asarray(axis,float))
    frames = [base[0],*(v[0] for v in anchors),now]
    for f in frames:
        tracking.validate(f)
    images = [tracking.fingerprint(f) for f in frames]
    require(len(set(images))==4)
    report = dict(images=images,authority=False,usable=False,reason='reference',matches=[],paths=[])
    a,b = (v['measurement'] for _,v in anchors)
    rows = report['rows'] = a['rows']
    require(rows==sorted(set(rows)) and all(type(x) is int and 4<=x<=7 for x in rows))
    if not all(fits(m,rows) for m in (a,b)):
        return report
    report['reason'] = 'reference_identity'
    src = [points(v) for _,v in anchors]
    if not agreed(*src,rows):
        return report
    loaded = sample(base[0],points(base[1]),(0.,0.),u,rows)
    target = tracking.contours(now)
    idx = np.array(rows)-4
    all_points = []
    for (old,_),ref in zip(anchors,src,strict=True):
        before = sample(old,ref,(0.,0.),u,rows)
        contour = tracking.contours(old)
        pair = [tracking.displacement(contour,target,np.median(ref[idx,j],axis=0),u) for j in range(2)]
        report['matches'].append(pair)
        if not all(supports(v) for v in pair):
            continue
        for i in range(len(tracking.RADII)):
            delta = [v[i]['mm'] for v in pair]
            current = sample(now,ref,delta,u,rows)
            all_points.append(current)
            report['paths'].append(dict(xyz=current.tolist(),loaded=tracking.measure(loaded,current),
                                        relative=tracking.measure(before,current)))
    if len(all_points)!=4:
        return dict(report,reason='unresolved_contours')
    if not all(fits(p[k],rows) for p in report['paths'] for k in ('loaded','relative')):
        return dict(report,reason='span_or_depth')
    if not all(agreed(x,y,rows) for x,y in combinations(all_points,2)):
        return dict(report,reason='different_rays')
    return dict(report,reason='corroborated',usable=True)


def agrees_with_flow(report,current):
    """Inspect the primary result only after all four surface estimates have been made."""
    m = current['measurement']
    return bool(not report['authority'] and report['usable'] and len(report['paths'])==4
                and m['action']=='in_band' and m['rows']==report['rows']
                and all(agreed(np.asarray(v['xyz']),points(current),m['rows']) for v in report['paths']))
