"""Symmetric two-column registration. Remeasure both observed depths after pixel correction."""
import numpy as np

import phase4_open_contour as prior
from phase4_open_contour import (tracking,K,local,project,require,span,ray,SCALES,values,refit,width,fixed,
                                 supports,compatible,MODES)


def align(x,y,mm,u):
    """Equal optical weights. Keep the full measured movement between corresponding rays."""
    require(x.shape==y.shape==(3,) and min(x[2],y[2])>0. and np.isfinite([x,y]).all()
            and np.isfinite(mm) and abs(mm)<=2.)
    predicted = x+.001*mm*u
    require(predicted[2]>0.)
    dx = project(predicted)-project(x)
    residual = project(y)-project(x)-dx
    if np.linalg.norm(ray(predicted)-ray(y))>1.:
        return None
    a,b = project(x)+.5*residual,project(y)-.5*residual
    require(np.linalg.norm((b-a)-dx)<1.e-8)
    return a,b


def projected(frame,view,source,current,rows,shifts,u):
    a,b = source.copy(),current.copy()
    for col,mm in zip((0,2),shifts,strict=True):
        positions = [[],[]]
        for r in rows:
            j = r-4
            uv = align(source[j,col],current[j,col],mm,u)
            if uv is None:
                return None
            for f,p,xyz,seen in zip((frame,view),uv,(a,b),positions,strict=True):
                point = local.lift(f[:2],p,K)
                cell = tuple(np.rint(p))
                if point is None or cell in seen:
                    return None
                seen.append(cell)
                xyz[j,col] = point
    return a,b


def compare(loaded,refs,current,axis):
    u = np.asarray(axis,float)
    require(u.shape==(3,) and np.isfinite(u).all() and abs(np.linalg.norm(u)-1.)<1.e-6)
    la,lv = loaded
    now,here = current
    rows = here['measurement']['rows']
    require(3<=len(rows)<=4 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8)) and refs)
    x,y = values(lv),values(here)
    require(width(x,y)==here['measurement'])
    a,b = refit(la,x,rows,(0,)),refit(now,y,rows,(0,))
    out = dict(rows=rows,raw=here['measurement'],outer=fixed(a,b,rows),comparisons={},authority=False)
    target = tracking.contours(now)
    idx = np.array(rows)-4
    for name,(frame,item) in refs.items():
        z = values(item)
        old = width(z,y)
        adjusted = fixed(refit(frame,z,rows,(0,)),b,rows)
        obs = [[],[]]
        if old['rows']==rows:
            before = tracking.contours(frame)
            obs = [tracking.displacement(before,target,np.median(z[idx,col],axis=0),u)
                   for col in (0,2)]
        tests = {}
        for i,label in enumerate(SCALES):
            pair = None
            if all(supports(v) for v in obs):
                pair = projected(frame,now,z,y,rows,[v[i]['mm'] for v in obs],u)
            tests[label] = dict(relative=fixed(*pair,rows) if pair else None,
                                loaded=fixed(a,pair[1],rows) if pair else None)
        out['comparisons'][name] = dict(raw=old,outer=adjusted,matches=obs,tests=tests)
    out['checks'] = verdict(out)
    return out


def verdict(out):
    rows = out['rows']
    refs = list(out['comparisons'].values())
    require(refs and not out['authority'] and all(list(c['tests'])==list(SCALES) for c in refs))
    passed = {k:compatible(out[k],rows) and all(compatible(c[k],rows) for c in refs) for k in ('raw','outer')}
    passed['registered'] = bool(compatible(out['outer'],rows) and all(
        len(c['matches'])==2 and all(supports(v) for v in c['matches']) and
        all(compatible(q[k],rows) for q in c['tests'].values() for k in ('relative','loaded')) for c in refs))
    return passed
