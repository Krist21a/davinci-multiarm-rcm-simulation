"""Test two source bearings per outer endpoint, with new native depth fits on both sides."""
import numpy as np

import phase4_stationary_rays as eye
from phase4_stationary_rays import tracking,points,require,optics


def paired(first,last,p,q,rows,seed):
    """Do not substitute depth. Both inner endpoints stay at their own measured positions."""
    a,b = np.zeros((4,4,3)),np.zeros((4,4,3))
    stations = []
    for r in rows:
        j = r-4
        ray = eye.hit(first,last,seed[j,0])
        ok = bool(ray and ray['accepted'] and min(p[j,1,2],q[j,1,2])>0.)
        stations.append(dict(row=r,hit=ray,visible=ok))
        if ok:
            a[j,0],b[j,0] = ray['before'],ray['current']
            a[j,2],b[j,2] = p[j,1],q[j,1]
    x = dict(stations=stations,width=None,identity=False,accepted=False)
    if not all(t['visible'] for t in stations):
        return x
    m = optics.support.primary.span(dict(facts=dict(xyz=a)),dict(facts=dict(xyz=b)))
    same = all(optics.agreement.agreed(t[:,[0,2]],src,rows) for t,src in ((a,p),(b,q)))
    ok = bool(same and m['action']=='in_band' and m['rows']==rows)
    return dict(x,width=m,identity=same,accepted=ok)


def observe(first,last,prior,near,now):
    for x in (first,last):
        tracking.validate(x)
    ids = [tracking.fingerprint(x) for x in (first,last)]
    require(len(set(ids))==2)
    rows = now['measurement']['rows']
    require(sorted(set(rows))==rows and len(rows)>=3 and set(rows)<=set(range(4,8))
            and now['measurement']['pair']==[1,14])
    p,q,seed = (points(x) for x in (prior,now,near))
    baseline = optics.support.primary.span(prior,now)
    methods = {k:paired(first,last,p,q,rows,bearing) for k,bearing in [('before',p),('near',seed)]}
    return dict(images=ids,rows=rows,baseline=baseline,methods=methods,authority=False,
                both=all(v['accepted'] for v in methods.values()))
