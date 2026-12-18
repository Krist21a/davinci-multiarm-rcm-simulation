"""Third approach only. Require both closed images to support the heading on their own."""
import numpy as np

from phase4_chain_visible import check,control,direction_error,estimate as combined


def estimate(plan,obs,ref,shots):
    check(len(obs)==len(shots)==2 and [s['digest'] for s in shots]==[v['digest'] for v in obs]
          and plan['prefix']==5 and len(plan['views'])==2,'wrong approach pair')
    raw = plan['views']+list(obs)
    check(all(direction_error(np.array(x[k]),np.array(y[k]))<=2. for x in raw for y in raw
              for k in ('u','v')),'raw direction spread')
    revised = []
    for o,s in zip(obs,shots,strict=True):
        check('axis' in s,'missing measured heading')
        u,v = o['u'],np.asarray(s['axis'])
        control.geo.orthogonal([u,v,np.cross(u,v)])
        check(max(direction_error(a,b) for a,b in zip((u,v),ref['axes'][:2],strict=True))<=2.,
              'single near exposure does not support heading')
        revised.append(dict(o,v=v))
    axes = control.consensus(revised)
    check(max(direction_error(a,b) for a,b in zip(axes[:2],ref['axes'][:2],strict=True))<=2.,
          'near pair does not support heading')
    return combined(plan,revised,ref)
