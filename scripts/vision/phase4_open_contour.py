"""Compare inner material changes with metal-masked native contours at fixed visible rows."""
import numpy as np

import phase4_material_transport as tracking
from phase4_material_transport import K,SCALE,local,project,require
from phase4_hold_adjacent import span
from phase4_return_wall import ray

MODES = ('raw','outer','registered')
SCALES = tuple(str(r) for r in tracking.RADII)


def width(a,b):
    return span(*(dict(facts=dict(xyz=p)) for p in (a,b)))


def values(item):
    xyz = np.array(item['facts']['xyz'],float)
    require(xyz.shape==(4,4,3) and np.isfinite(xyz).all() and (xyz[:,:,2]>=0.).all())
    return xyz


def refit(frame,xyz,rows,cols):
    """Fresh native depth on every ray. Missing one keeps the entire comparison unavailable."""
    out = xyz.copy()
    for r in rows:
        for col in cols:
            point = xyz[r-4,col]
            if point[2]<=0.:
                return None
            new = local.lift(frame[:2],project(point),K)
            if new is None:
                return None
            out[r-4,col] = new
    return out


def compatible(m,rows):
    return bool(m and m['usable'] and m['action']=='in_band' and m['rows']==rows and
                len(rows)>=3 and abs(m['e_out_mm'])<=.12 and 0.<=m['MAD_out_mm']<=.15)


def fixed(a,b,rows):
    if a is None or b is None:
        return None
    m = width(a,b)
    return m if m['rows']==rows else None


def registered(ref,view,motion,u,source,current,rows):
    """A matched material shift locates a ray, never the depth along it."""
    if motion is None or source is None or current is None:
        return None
    b = current.copy()
    for r in rows:
        j = r-4
        x,y = source[j,2],current[j,2]
        if min(x[2],y[2])<=0.:
            return None
        q = x+.001*motion*u
        if q[2]<=0. or np.linalg.norm(ray(q)-ray(y))>1.:
            return None
        b[j,2] = q
    a = refit(ref,source,rows,(2,))
    b = refit(view,b,rows,(2,))
    if a is None or b is None:
        return None
    return a,b


def supports(matches):
    if len(matches)!=2 or any(q['mm'] is None or q['cycle_px'] is None for q in matches):
        return False
    a,b = matches
    return bool(all(np.isfinite([q['mm'],q['cycle_px']]).all() and abs(q['mm'])<=2.
                    and 0.<=q['cycle_px']<=SCALE for q in matches) and abs(a['mm']-b['mm'])<=.15)


def compare(loaded,refs,current,axis):
    """Each reference carries its own pixels and observation. No best-source selection."""
    u = np.asarray(axis,float)
    require(u.shape==(3,) and np.isfinite(u).all() and abs(np.linalg.norm(u)-1.)<1.e-6)
    la,lv = loaded
    now,here = current
    rows = here['measurement']['rows']
    require(3<=len(rows)<=4 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8)) and refs)
    x,y = values(lv),values(here)
    require(width(x,y)==here['measurement'])
    a,b = refit(la,x,rows,(0,)),refit(now,y,rows,(0,))
    support = fixed(a,b,rows)
    out = dict(rows=rows,raw=here['measurement'],outer=support,comparisons={},authority=False)
    target = tracking.contours(now)
    idx = np.array(rows)-4
    for name,(frame,item) in refs.items():
        z = values(item)
        old = width(z,y)
        origin = refit(frame,z,rows,(0,))
        adjusted = fixed(origin,b,rows)
        matches = []
        if old['rows']==rows:
            centre = np.median(z[idx,2],axis=0)
            matches = tracking.displacement(tracking.contours(frame),target,centre,u)
        tests = {}
        for i,label in enumerate(SCALES):
            moved = matches[i]['mm'] if supports(matches) else None
            pair = registered(frame,now,moved,u,origin,b,rows)
            tests[label] = dict(relative=fixed(*pair,rows) if pair else None,
                                loaded=fixed(a,pair[1],rows) if pair else None)
        out['comparisons'][name] = dict(raw=old,outer=adjusted,matches=matches,tests=tests)
    out['checks'] = verdict(out)
    return out


def verdict(out):
    rows = out['rows']
    comparisons = list(out['comparisons'].values())
    require(comparisons and not out['authority'] and
            all(list(c['tests'])==list(SCALES) for c in comparisons))
    passed = {mode:compatible(out[mode],rows) and all(compatible(c[mode],rows) for c in comparisons)
              for mode in ('raw','outer')}
    passed['registered'] = bool(compatible(out['outer'],rows) and
        all(supports(c['matches']) and all(compatible(q[k],rows) for q in c['tests'].values()
            for k in ('relative','loaded')) for c in comparisons))
    return passed
