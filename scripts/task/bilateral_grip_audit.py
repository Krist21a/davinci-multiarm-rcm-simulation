"""Independent world-space line/triangle audit of the live PBD contact report."""
import numpy as np


def edge_depths(nodes, points, inward, along):
    """Inward distances in mm at each point's own station on a deformed side edge."""
    stations = nodes@along
    target = points@along
    if (not np.all(np.diff(stations) > 0) or np.any(target < stations[0]-1e-10)
            or np.any(target > stations[-1]+1e-10)):
        raise ValueError('folded edge or point beyond side boundary')
    return (points@inward-np.interp(target, stations, nodes@inward))*1000


def inner_face(nodes, normal, vertices, faces, side):
    """Nearest exposed height from inside the pair, measured from each node."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    e, f = b-a, c-a
    p = np.cross(normal, f)
    det = np.einsum('ij,ij->i', e, p)
    valid = np.abs(det) > 1e-16
    heights = []
    for x in nodes:
        s = x-a
        q = np.cross(s, e)
        with np.errstate(invalid='ignore', divide='ignore'):
            u = np.einsum('ij,ij->i', s, p)/det
            v = (q@normal)/det
            t = np.einsum('ij,ij->i', f, q)/det
        hit = valid & (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
        if not hit.any():
            raise ValueError('missing opposing jaw triangle')
        heights.append(np.min(t[hit]*side))
    return np.array(heights)


def verify(nodes, tcp, upper, lower, contacts, thickness, minimum):
    ids = [c['node'] for c in contacts]
    if len(set(ids)) != len(ids) or len(ids) < minimum or min(ids) < 0 or max(ids) >= len(nodes):
        raise ValueError('invalid node support')
    points = nodes[ids]
    axis = tcp[:, 1]
    top = inner_face(points, axis, *upper, 1)
    bottom = inner_face(points, axis, *lower, -1)
    heights = (points-tcp[:, 3])@axis
    for measured, expected in ((heights+top, 'upper'), (heights-bottom, 'lower')):
        if not np.allclose(measured, [c[expected] for c in contacts], rtol=0, atol=1e-8):
            raise ValueError('world mesh disagrees with solver')
    sides = np.concatenate([top, bottom])
    if not np.all((0 < sides) & (sides < thickness/2)):
        raise ValueError('non-compressive or wrong side')
    return dict(nodes=len(ids), gap_mm=[float(op(top+bottom)*1000) for op in (np.min, np.max)],
                min_side_compression_mm=float((thickness/2-sides.max())*1000))
