"""Estimate the approaching sheet heading from corroborated exposures at two poses."""
from unittest.mock import patch

import numpy as np

import phase4_third_shared as third
from phase4_approach_live import geo,measurement,tags,visible
from phase4_chain_visible import check,control,direction_error


def estimate(plan,views,ref,shots,*,mode):
    check(mode in ('cross','leave') and len(views)==len(shots)==2 and
          [s['digest'] for s in shots]==[o['digest'] for o in views] and plan['prefix']==5
          and len(plan['views'])==2,'invalid approach evidence')
    raw = plan['views']+list(views)
    check(all(direction_error(np.array(x[k]),np.array(y[k]))<=2. for x in raw for y in raw
              for k in ('u','v')),'raw direction spread')
    near = []
    for o,m in zip(views,shots,strict=True):
        check('axis' in m,'missing current wall')
        u,v = o['u'],geo.array(m['axis'],(3,))
        geo.orthogonal([u,v,np.cross(u,v)])
        near.append(dict(o,v=v))
    axes,info = visible.estimate(plan,near,ref)
    parked = [{k:np.asarray(r[k]) for k in ('u','v')} for r in plan['views']]
    all_views = parked+near
    groups = [near]
    if mode=='cross':
        groups += [[p,n] for p in parked for n in near]
    else:
        groups += [all_views[:i]+all_views[i+1:] for i in range(4)]
    drift = []
    for group in groups:
        pose = control.consensus(group)
        drift.append(max(direction_error(a,b) for a,b in zip(pose[:2],ref['axes'][:2],strict=True)))
    check(max(drift)<=2.,'uncorroborated approach heading')
    return axes,dict(info,assessment=mode,group_drift_deg=drift)


def near(d,n,station,*args,mode,shared=True):
    check(n==2,'wrong approach')
    cycle = d['cycles']['2']
    rotation = geo.orthogonal(station['cam_R'])

    def corrected(views,ref):
        shots = [measurement(cycle['images'][key],o,rotation)
                 for key,o in zip(tags(2)[:2],views,strict=True)]
        return estimate(cycle['approach'],views,ref,shots,mode=mode)

    with patch.object(visible.local,'estimate',corrected):
        if not shared:
            return visible.local.near(d,n,station,*args)
        with patch.object(third.current,'proposal',third.physical):
            return visible.local.near(d,n,station,*args)
