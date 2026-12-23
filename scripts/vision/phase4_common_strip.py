"""Optical abstention study. Shared, visible material only. No motion output."""
import numpy as np

from phase4_corner_depth import original,local,K,RADII,require

# Fixed optical neighbourhoods from the earlier corner-depth audit. Offset the
# two surface samples together, never the measured displacement or either gate.
OFFSETS = tuple(reversed(RADII))
PULL = 'would_pull'


def screen(hd,t,measurements,wide):
    """Try only a double miss. Neither disagreement nor a previous veto is eligible."""
    checks = []
    for sample in measurements:
        a,b = sample['primary'],sample['chord']
        if a['action']==b['action']=='missing':
            continue
        checks.append(a['action']==PULL and t['jaw_mm'] is not None and t['corner_mm'] is not None
                      and original.agrees(a,b,t['jaw_mm'],t['corner_mm']))
    supported = len(checks)>=2 and all(checks)
    eligible = bool(hd=='missing' and all(t[k]['action']=='missing' for k in ('guarded','corner','chord'))
                    and t['jaw'] and t['jaw']['valid'])
    return dict(eligible=eligible,supported=supported,inward=wide=='inward',
                candidate=eligible and supported and wide=='inward',authority=False)


def classify(image,p):
    rgb,z = image
    x,y = np.rint(p).astype(int)
    r = RADII[0]
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<r:
        return 'border'
    pixel = rgb[y:y+1,x:x+1]
    if not local.face(pixel)[0,0]:
        return 'metal' if local.metal(pixel)[0,0] else 'other'
    return 'depth' if not np.isfinite(z[y,x]) or z[y,x]<=0. else 'fit'


def evaluate(ref,now,anchor,inner,u,chord,t):
    a,b = np.asarray(anchor,float),np.asarray(inner,float)
    u,chord = original.unit(u),original.unit(chord)
    require(a.shape==(4,4,3) and b.shape==(4,3) and np.isfinite(a).all() and np.isfinite(b).all()
            and u@chord>=np.cos(np.deg2rad(2.)))
    rows = np.flatnonzero(a[:,0,2]>0.)
    if len(rows)<3 or not t['corners']:
        return dict(reasons=[],samples=[])
    pts = local.rays(a[rows,0],K)
    centre = np.median(pts,axis=0)
    tips = [original.corner(f,centre) for f in (ref,now)]
    require(tips==t['corners'] and all(tips))
    shift = np.subtract(tips[1]['uv'],tips[0]['uv'])
    if max(abs(shift))>=local.SEARCH:
        return dict(reasons=[],samples=[])
    # Positive optical transverse direction, adjusted per ray for perspective.
    uv = local.rays(a[rows,0]+.001*u,K)-pts
    lengths = np.linalg.norm(uv,axis=1)
    require(min(lengths)>0.)
    uv /= lengths[:,None]
    samples,reasons = [],[]
    for offset in (0,*OFFSETS):
        x,y = np.zeros_like(a),np.zeros_like(a)
        x[:,2],y[:,2] = a[:,2],b
        seen = [set(),set()]
        for r,p in zip(rows,pts+offset*uv,strict=True):
            q = p+shift
            left,right = local.lift(ref,p,K),local.lift(now,q,K)
            if not offset:
                reasons.append([int(r+4),'ok' if left is not None else classify(ref,p),
                                'ok' if right is not None else classify(now,q)])
            if left is None or right is None:
                continue
            pair = [tuple(np.rint(w).astype(int)) for w in (p,q)]
            if offset and any(v in s for v,s in zip(pair,seen,strict=True)):
                continue
            for v,s in zip(pair,seen,strict=True):
                s.add(v)
            x[r,0],y[r,0] = left,right
        primary,second = original.span(x,y,u),original.span(x,y,chord)
        if offset:
            samples.append(dict(offset=offset,primary=primary,chord=second))
        else:
            require(np.array_equal(x,t['reference']) and np.array_equal(y,t['current'])
                    and primary==t['corner'] and second==t['chord'])
    return dict(reasons=reasons,samples=samples)
