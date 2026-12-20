"""Remeasure the same camera rays in two stationary exposures. Never transfer source depth."""
import numpy as np

import phase4_pooled_return as optics
from phase4_post_common_ray import tracking,require,endpoint,project,points


def hit(old,now,p):
    """Measure the original continuous bearing in both images. Each needs its own skin centre."""
    if p[2]<=0.:
        return None
    uv = project(p)
    a,b = [endpoint(frame,uv) for frame in (old,now)]
    if a is None or b is None:
        return None
    require(np.isfinite([a,b]).all() and max(np.linalg.norm(project(x)-uv) for x in (a,b))<1.e-6)
    residuals = [float(1000.*np.linalg.norm(x-y)) for x,y in ((p,a),(a,b),(p,b))]
    return dict(pixel=uv.tolist(),before=a.tolist(),current=b.tolist(),errors_mm=residuals,
                accepted=max(residuals)<=.12)


def observe(old,now,refs,direct):
    """Use the same accepted outer row identities and the current independently observed inner ones."""
    for frame in (old,now):
        tracking.validate(frame)
    ids = [tracking.fingerprint(f) for f in (old,now)]
    require(len(set(ids))==2 and list(refs)[0]=='arrival' and len(refs)>=2)
    last = list(refs)[-1]
    ref = refs[last]
    rows = ref['measurement']['rows']
    require(len(rows)>=3 and sorted(set(rows))==rows and set(rows)<=set(range(4,8))
            and ref['measurement']['pair']==[1,14] and ref['measurement']['action']=='in_band')
    before,inner = points(ref),points(direct)
    stations = []
    xyz = np.zeros((4,4,3))
    for r in rows:
        j = r-4
        sample = hit(old,now,before[j,0])
        if sample is not None and sample['accepted']:
            xyz[j,0] = sample['current']
        stations.append(dict(row=r,hit=sample,inner=bool(inner[j,1,2]>0.)))
    proof = dict(images=ids,rows=rows,stations=stations,available=False,accepted=False,authority=False)
    if not all(s['inner'] and s['hit'] and s['hit']['accepted'] for s in stations):
        return proof
    here = optics.support.paired(dict(points=direct['points'],facts=dict(xyz=xyz)),direct)
    widths = {k:optics.support.primary.span(ref,here) for k,ref in refs.items()}
    here.update(measurement=widths['arrival'])
    aligned = all(a is not None and b is not None and np.linalg.norm(np.array(a)-b)<=1.
                  for ref in refs.values() for r in rows for a,b in [(ref['points'][r-4],direct['points'][r-4])])
    native = [tuple(np.rint(s['hit']['pixel'])) for s in stations]
    separate = len(set(native))==len(rows)
    visible = optics.support.source.sensor.visibility.inspect(here)['good']
    agreed = {k:optics.agreement.agreed(points(ref),points(here),rows) for k,ref in refs.items()
              if k not in ('arrival','third_arrival')}
    ok = bool(visible and aligned and separate and all(agreed.values()) and all(
              w['action']=='in_band' and w['rows']==rows for w in widths.values()))
    return dict(proof,available=True,widths=widths,agreed=agreed,current=here,aligned=aligned,
                visible=visible,separate=separate,accepted=ok)
