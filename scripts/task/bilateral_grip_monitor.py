"""Jaw-relative material motion and bilateral support for the unmarked coupon."""
import numpy as np

from bilateral_grip_audit import edge_depths


def reference(contacts):
    return {c['node']: c['local_xyz'] for c in contacts}


def measure(nodes, tcp, contacts, ref, retained, inward, along, edge_col,
            thickness, minimum, depth_mm, slip_mm):
    """Never drop departed points from the drift calculation or reset on slip."""
    flat = nodes.reshape(-1, 3)
    ids = [c['node'] for c in contacts]
    if (len(ref) < minimum or len(ids) != len(set(ids))
            or any(type(i) is not int or not 0 <= i < 13*24 for i in [*ref, *ids])):
        raise ValueError('invalid support labels')
    if (not np.isfinite(nodes).all() or not np.isfinite(tcp).all()
            or not np.allclose(tcp[:, :3].T@tcp[:, :3], np.eye(3), atol=1e-6, rtol=0)):
        raise ValueError('invalid monitor geometry')
    local = (flat-tcp[:, 3])@tcp[:, :3]
    for c in contacts:
        point = local[c['node']]
        if (not np.allclose(point, c['local_xyz'], atol=1e-8, rtol=0)
                or not 0 < point[1]-c['lower'] < thickness/2
                or not 0 < c['upper']-point[1] < thickness/2):
            raise ValueError('inconsistent opposing compression')
    change = local[list(ref)]-np.asarray(list(ref.values()))
    drift = float(np.median(np.linalg.norm(change[:, [0, 2]], axis=1))*1000)
    common = retained.intersection(ids)
    depth = float(edge_depths(nodes[:, edge_col], flat[ids], inward, along).max()) if ids else 0.
    if not np.isfinite([depth, drift]).all():
        raise ValueError('invalid support measurement')
    if not ids:
        state = 'lost'
    elif len(common) < minimum or depth < depth_mm:
        state = 'weak'
    elif drift >= slip_mm:
        state = 'slip'
    else:
        state = 'stable'
    return dict(state=state, drift_mm=drift, deepest_mm=depth, retained=sorted(common))


class GripHold(ValueError):
    """An alarm that cannot be handled at the current cutter pose."""


def intervention(health, parked, available):
    bad = [a for a, item in health.items() if item['state'] != 'stable']
    if not bad:
        return None
    if not parked or not available or len(bad) != 1:
        raise GripHold('hold: cannot recover grip in this state')
    return bad[0]
