"""State-based support decisions for the bilateral continuous grasp screen."""
import numpy as np

import bilateral_grip_audit as geometry


def shift(base, layer_m, offset):
    if not np.isfinite([base, layer_m, offset]).all() or layer_m <= 0 or not -.15 <= offset <= 0:
        raise ValueError('invalid entry settings')
    scale = min(1., max(0., (.60-layer_m*1000)/.10))
    return round(base+offset*scale, 9)


def prefer_centre(plan):
    here, other = plan['current_mm'], plan['alternative_mm']
    if not (0 < other <= here <= 3.6 and np.isfinite([here, other]).all()):
        raise ValueError('invalid re-entry')
    for key in ('current_ids', 'alternative_ids'):
        if len(set(plan[key])) != len(plan[key]):
            raise ValueError('duplicate overlap')
    return other if len(plan['alternative_ids']) >= max(2, len(plan['current_ids'])) else here


def supports(xyz, contacts, u, v, layer_m):
    result = {}
    for arm, sign, col in [('psm1', 1, 0), ('psm3', -1, -1)]:
        cs = contacts[arm]
        ids = [c['node'] for c in cs]
        if len(set(ids)) != len(ids) or len(ids) < 3 or min(ids) < 0 or max(ids) >= 13*24:
            raise ValueError('invalid support IDs')
        points = xyz.reshape(-1, 3)[ids]
        depths = geometry.edge_depths(xyz[:, col], points, sign*u, v)
        deep = []
        for c, depth in zip(cs, depths):
            y = c['local_xyz'][1]
            a, b = y-c['lower'], c['upper']-y
            if not (np.isfinite(depth) and 0 < min(a, b) <= max(a, b) < layer_m/2
                    and np.isfinite([a, b, layer_m]).all()):
                raise ValueError('invalid bilateral observation')
            if depth >= 2.50:
                deep.append(dict(node=c['node'], margin_mm=(layer_m/2-max(a, b))*1000))
        result[arm] = sorted(deep, key=lambda item:item['node'])
    return result


def step_limit(normal, limited, resumed, support, request):
    if not (0 < limited <= normal <= .025 and np.isfinite(request)):
        raise ValueError('invalid feedback limits')
    left, right = (len(support[a]) for a in ('psm1', 'psm3'))
    vulnerable = min(left, right) < 2 or max(left, right) <= 2
    return limited if resumed and request < 0 and vulnerable else normal
