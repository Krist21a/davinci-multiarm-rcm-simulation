"""Compare optical motion models from the same reference images before checking later views."""
from itertools import combinations
import numpy as np

import phase4_outer_consensus as base
from phase4_outer_consensus import surface,tracking,eye,require,compatible,values,ray,assemble,estimate


def register(loaded,refs,now,observed,axis,near):
    """Share only the old images. The native rim and gradient fits do not take each other's motion."""
    require(len(refs)>=2 and near['usable'] and not near['authority'] and len(near['paths'])==4)
    views = list(refs.values())
    ids = [tracking.fingerprint(a) for a in (loaded[0],*(v[0] for v in views),now)]
    rows = near['rows']
    require(len(set(ids))==len(ids) and ids[:3]+ids[-1:]==near['images']
            and all(compatible(q['measurement'],rows) for _,q in views))
    result = estimate(now,views[:2],observed,near['paths'],rows)
    choices = assemble(now,loaded[1],observed,near['paths'],result) if result['usable'] else []
    output = dict(images=ids,estimate=result,observations=choices,registration=[],authority=False,usable=False)
    if not choices or not all(compatible(x['measurement'],rows) and
            eye.source.sensor.visibility.inspect(x)['good'] for x in choices):
        return output
    if not all(surface.agreed(surface.points(a),surface.points(b),rows) for a,b in combinations(choices,2)):
        return output
    output['registration'] = [eye.contour.compare(loaded,refs,(now,item),axis) for item in choices]
    output['usable'] = all(v['checks']['registered'] for v in output['registration'])
    return output


def residuals(direct,targets,estimate):
    """Report pairwise disagreements even where no depth-confirmed registration is possible."""
    require(len(targets['paths'])==4 and not targets['authority'] and not estimate['authority'])
    results = []
    for i,s in enumerate(estimate['stations']):
        r = s['row']
        require(r==targets['rows'][i])
        p = values(direct)[r-4,0]
        one = [np.asarray(x['xyz'])[r-4,0] for x in targets['paths']]
        two = [np.asarray(x['xyz']) for x in s['tests'] if x]
        item = dict(row=r,measured=bool(p[2]>0.),complete=False)
        results.append(item)
        if len(two)==4 and all(t[2]>0. for t in one):
            widths = [float(np.linalg.norm(ray(a)-ray(b))) for a,b in zip(one,two,strict=True)]
            item.update(complete=True,one=base.diameter(one),two=base.diameter(two),paired=widths,
                        cross=base.diameter(one+two),full=base.diameter(one+two+([p] if p[2]>0. else [])))
    return results
