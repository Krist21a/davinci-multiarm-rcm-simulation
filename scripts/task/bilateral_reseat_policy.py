"""Observe bilateral compression before probing and bound the fourth approach."""
import numpy as np

import bilateral_multipoint_policy as geometry
from bilateral_continuous_policy import supports


def deep_ids(snapshot, contacts, layer):
    with np.load(snapshot, allow_pickle=False) as z:
        points = supports(z['nodes'].reshape(14, 24, 3), contacts, z['u'], z['v'], layer)
    return {a: [item['node'] for item in items] for a, items in points.items()}


def needs_reseat(ids, adjusted):
    if set(ids) != {'psm1', 'psm3'} or any(len(set(items)) != len(items) for items in ids.values()):
        raise ValueError('invalid deep IDs')
    if len(ids['psm3']) < 2:
        raise ValueError('support jaw lacks two deep points')
    if len(ids['psm1']) >= 2:
        return False
    if adjusted:
        raise ValueError('insufficient deep contact after correction')
    return True


def correction(snapshot, cfg, layer, max_mm):
    """Translate the measured closed meshes relative to the material, with no solver intervention."""
    with np.load(snapshot, allow_pickle=False) as z:
        u, v, tcp = z['u'], z['v'], z['tcp']
        nodes = z['nodes'].reshape(14, 24, 3)
        meshes = [(z[key], z[key+'_faces']) for key in geometry.FACES]
    delta = (3.2-cfg['depth_mm'])*u + (1.4-cfg['shift_mm'])*v
    if not 0 < np.linalg.norm(delta) <= min(.70, max_mm)+1e-10:
        raise ValueError('correction outside displacement budget')
    edge = nodes[:, 0]
    points = nodes[:13].reshape(-1, 3)
    valid = np.flatnonzero((points@v >= edge[0]@v) & (points@v <= edge[-1]@v))
    ids = valid[geometry.audit.edge_depths(edge, points[valid], u, v) >= 2.5]
    possible = []
    for i in ids:
        point = points[i]-.001*delta
        try:
            top, bottom = [geometry.audit.inner_face([point], tcp[:, 1], m, f, s)[0]
                           for (m, f), s in zip(meshes, (1, -1))]
        except ValueError as exc:
            if str(exc) != 'missing opposing jaw triangle':
                raise
            continue
        if 0 < top+bottom < layer and min(top, bottom) >= -layer/2:
            possible.append(int(i))
    return dict(depth_mm=3.2, shift_mm=1.4, delta_mm=delta.tolist(), projected_ids=possible)


def lead(first, before, after, v, mm, target, record):
    """Use only the three observed material points, after the parent's stale check."""
    if not np.isfinite([first, before, after, v, target]).all() or not np.isclose(v@v, 1.) or mm != 2.:
        raise ValueError('invalid fourth approach')
    residual, travel = after-first, after-before
    forecast = residual+5*travel
    speed = np.linalg.norm(travel)
    if np.linalg.norm(residual) >= .00005:
        raise ValueError('stale before advance')
    if (np.linalg.norm(forecast) < .00005 and forecast@residual < 0
            and np.linalg.norm(residual) < np.linalg.norm(before-first) and speed >= .000005):
        start = first-.001*mm*v
        direction = first+travel*(.0000125/speed)-start
        target = start+direction*min(1., .001*mm/np.linalg.norm(direction))
        if np.linalg.norm(target-first) > .0000125+1e-12 or np.linalg.norm(target-after) >= .00005:
            raise ValueError('lead outside approach bounds')
        record = dict(record, refreshed=True, lead=True, target_m=target.tolist())
    return target, record
