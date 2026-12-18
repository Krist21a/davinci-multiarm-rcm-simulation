"""Require the four near exposures to corroborate the parked-plus-near material direction."""
import numpy as np

import phase4_chain_visible as visible
from phase4_chain_visible import check,direction_error,control


def estimate(plan,obs,ref,shots):
    check(len(obs)==len(shots)==4 and [s['digest'] for s in shots]==[o['digest'] for o in obs]
          and len({o['digest'] for o in obs})==4,'wrong observed direction')
    views = plan['views']+list(obs)
    check(all(direction_error(np.array(x[k]),np.array(y[k]))<=2. for k in ('u','v')
              for x in views for y in views),'raw direction spread')
    local = []
    for o,m in zip(obs,shots,strict=True):
        check('axis' in m,'missing wall')
        axis = np.array(m['axis'])
        control.geo.orthogonal([o['u'],axis,np.cross(o['u'],axis)])
        local.append(dict(o,v=axis))
    # A parked measurement cannot overrule the four current images.
    axes = control.consensus(local)
    drift = max(direction_error(a,b) for a,b in zip(axes[:2],ref['axes'][:2],strict=True))
    check(drift<=2.,'unsupported near heading')
    return visible.estimate(plan,local,ref)
