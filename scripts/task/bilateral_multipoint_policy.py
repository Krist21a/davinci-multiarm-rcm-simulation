"""Geometric re-entry, simultaneous observations and bounded endpoint refresh."""
import numpy as np

import bilateral_grip_audit as audit

LIMIT_M = .00005
FACES = ('yaw_ref1_respondable_visual', 'yaw_ref2_respondable_visual')


def flags(health, contacts, policy, depth):
    drift = health['drift_mm']
    if not np.isfinite([drift, health['deepest_mm']]).all() or drift < 0:
        raise ValueError('invalid grip measurement')
    return dict(lost=not contacts,
                weak=bool(contacts) and (len(health['retained']) < policy['minimum_nodes']
                                         or health['deepest_mm'] < depth),
                slip=bool(contacts) and drift >= policy['slip_mm'])


def deep_ids(nodes, contacts, u, v, depth):
    ids = [c['node'] for c in contacts]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate support')
    values = audit.edge_depths(nodes[:, 0], nodes.reshape(-1, 3)[ids], u, v)
    return sorted(i for i, x in zip(ids, values) if x >= depth)


def candidates(nodes, u, v, grip, spec, depth, snapshot):
    """Count potential overlaps on an uncompressed sheet, never assign contacts."""
    p = grip['arms']['psm1']
    edge = nodes[:, 0]
    origin = edge[6:8].mean(0)+.001*(p['shift_mm']*v-.05*np.cross(u, v))
    layer = grip['layer_m']
    ids = np.arange(13*24)
    xyz = nodes.reshape(-1, 3)[ids]
    stations = edge@v
    valid = (xyz@v >= stations[0]) & (xyz@v <= stations[-1])
    ids, xyz = ids[valid], xyz[valid]
    inside = audit.edge_depths(edge, xyz, u, v) >= depth
    ids, xyz = ids[inside], xyz[inside]
    with np.load(snapshot, allow_pickle=False) as f:
        tcp = f['tcp']
        meshes = [(f[key], f[key+'_faces']) for key in FACES]
    axis = tcp[:, 1]
    if not np.isfinite(nodes).all() or not np.isfinite(tcp).all() or not np.isclose(axis@axis, 1.):
        raise ValueError('invalid re-entry geometry')

    def project(command):
        shift = origin+command*.001*u-tcp[:, 3]
        possible = []
        for i, point in zip(ids, xyz-shift):
            try:
                top, bottom = [audit.inner_face([point], axis, m, faces, sign)[0]
                               for (m, faces), sign in zip(meshes, (1, -1))]
            except ValueError as exc:
                if str(exc) != 'missing opposing jaw triangle':
                    raise
                continue
            if 0 < top+bottom < layer and min(top, bottom) >= -layer/2:
                possible.append(int(i))
        return possible

    current = p['depth_mm']
    alternate = min(current, spec['fallback_depth_mm'])
    here = project(current)
    other = project(alternate) if alternate < current else here
    chosen = alternate if len(here) < spec['minimum_deep'] <= len(other) else current
    return dict(current_mm=current, alternative_mm=alternate, current_ids=here,
                alternative_ids=other, selected_mm=chosen)


def endpoint(initial, before_open, after_open, v, advance_mm):
    """Predict only to trigger a refresh. Aim at a measured point, never at a prediction."""
    if (not np.isfinite([initial, before_open, after_open, v]).all()
            or not np.isfinite(advance_mm) or advance_mm <= 0 or not np.isclose(v@v, 1.)):
        raise ValueError('invalid approach')
    predicted = after_open-initial+5*(after_open-before_open)
    forecast = float(np.linalg.norm(predicted))
    if np.linalg.norm(after_open-initial) >= LIMIT_M:
        raise ValueError('stale before advance')
    update = forecast >= LIMIT_M
    target = initial
    if update:
        length = advance_mm*.001
        start = initial-length*v
        delta = after_open-start
        if delta@v <= 0:
            raise ValueError('reversed approach')
        target = start+delta*min(1., length/np.linalg.norm(delta))
    return target, dict(forecast_mm=forecast*1000, refreshed=update, target_m=target.tolist())
