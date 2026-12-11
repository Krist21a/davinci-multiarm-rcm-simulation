"""Pure pinhole and mask-footprint geometry helpers for Phase 3.1 projection work."""
import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union


def _vector3(name, value):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite 3-vector')
    return array


def _matrix3(name, value):
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3) or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite 3x3 matrix')
    return array


def _angles(value):
    array = np.asarray(value, dtype=float)
    if array.shape != (2,) or not np.isfinite(array).all():
        raise ValueError('angles must be two finite degree angles')
    return array


def _frame_parts(wh, focal):
    wh = np.asarray(wh, dtype=float)
    focal = np.asarray(focal, dtype=float)
    if wh.shape != (2,) or not np.isfinite(wh).all() or np.any(wh <= 0):
        raise ValueError('image shape must be two positive finite values')
    if focal.shape != () or not np.isfinite(focal) or focal <= 0:
        raise ValueError('focal length must be a positive finite scalar')
    return wh, float(focal)


def _points(name, value, width):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite (N,{width}) array')
    return array


def _depths(z, count):
    try:
        depths = np.asarray(np.broadcast_to(z, (count,)), dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError('depth must be scalar or broadcastable to the point count') from exc
    if not np.isfinite(depths).all() or np.any(depths <= 0):
        raise ValueError('depth values must be positive and finite')
    return depths


def rotation(home, x, y, angles):
    home = _vector3('home', home)
    x = _vector3('x', x)
    y = _vector3('y', y)
    angles = _angles(angles)
    home_norm = np.linalg.norm(home)
    if home_norm == 0:
        raise ValueError('home must be nonzero')
    home_unit = home / home_norm
    yaw, pitch = np.deg2rad(angles)
    steps = np.array([np.tan(yaw), np.tan(pitch)])
    if not np.isfinite(steps).all():
        raise ValueError('angles produce a nonfinite direction')
    direction = home + steps[0] * x + steps[1] * y
    norm = np.linalg.norm(direction)
    scale = home_norm + abs(steps[0]) * np.linalg.norm(x) + abs(steps[1]) * np.linalg.norm(y)
    if not np.isfinite(norm) or norm <= np.finfo(float).eps * scale:
        raise ValueError('degenerate target direction')
    direction = direction / norm
    cosine = float(home_unit @ direction)
    if not np.isfinite(cosine) or 1.0 + cosine <= 0.0:
        raise ValueError('opposite target direction has no unique minimal rotation')
    v = np.cross(home_unit, direction)
    if not np.isfinite(v).all():
        raise ValueError('nonfinite rotation axis')
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    result = np.eye(3) + K + K @ K / (1.0 + cosine)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite rotation')
    return result


def pose_at(R, t, pivot, home, x, y, q0, q1):
    R = _matrix3('R', R)
    t = _vector3('t', t)
    pivot = _vector3('pivot', pivot)
    q0 = _angles(q0)
    q1 = _angles(q1)
    D = rotation(home, x, y, q1) @ rotation(home, x, y, q0).T
    return D @ R, pivot + D @ (t - pivot)


def lift(uv, z, R, t, wh, focal):
    uv = _points('uv', uv, 2)
    R = _matrix3('R', R)
    t = _vector3('t', t)
    wh, focal = _frame_parts(wh, focal)
    depths = _depths(z, len(uv))
    xy = (wh / 2 - 0.5 - uv) * depths[:, None] / focal
    local = np.concatenate((xy, depths[:, None]), axis=1)
    return local @ R.T + t


def project(world, R, t, wh, focal):
    world = _points('world', world, 3)
    R = _matrix3('R', R)
    t = _vector3('t', t)
    wh, focal = _frame_parts(wh, focal)
    pc = (world - t) @ R
    if not np.isfinite(pc).all() or np.any(pc[:, 2] <= 0):
        raise ValueError('world points must project to finite positive camera depth')
    return wh / 2 - 0.5 - focal * pc[:, :2] / pc[:, 2, None]


def mask_polygons(mask):
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError('mask must be two-dimensional')
    if array.dtype == bool:
        binary = array
    else:
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all() or not np.all((array == 0) | (array == 1)):
            raise ValueError('mask must be binary')
        binary = array.astype(bool)
    if not binary.any():
        raise ValueError('mask must contain at least one true pixel')

    boxes = []
    for row_index, row in enumerate(binary):
        padded = np.concatenate(([False], row, [False]))
        changes = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for start, end in zip(starts, ends):
            boxes.append(box(start - 0.5, row_index - 0.5, end - 0.5, row_index + 0.5))
    union = unary_union(boxes)
    if union.is_empty:
        raise ValueError('mask footprint is empty')
    if isinstance(union, Polygon):
        polygons = [union]
    elif isinstance(union, MultiPolygon):
        polygons = list(union.geoms)
    else:
        raise ValueError('mask footprint union did not produce polygons')

    result = []
    for polygon in polygons:
        polygon = polygon.simplify(0.0, preserve_topology=True)
        outer = np.asarray(polygon.exterior.coords, dtype=float)
        holes = [np.asarray(ring.coords, dtype=float) for ring in polygon.interiors]
        result.append((outer, holes))
    return result
