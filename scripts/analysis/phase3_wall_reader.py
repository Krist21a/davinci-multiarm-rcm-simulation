"""Development-only RGB-D hypothesis for the first five rows of a thick marked coupon."""
import numpy as np
from scipy import ndimage

import m5_v3_corridor_v5 as strips

RIM = np.rint(np.array([.62, .24, .29])*255).astype(int)
SKIN = np.rint(np.array([.86, .42, .48])*255).astype(int)


def color(rgb, reference):
    return (np.abs(rgb.astype(np.int16)-reference) <= 1).all(axis=2)


def grid(rgb, z, far):
    """Decode material stations in image coordinates without extrinsics or a fixture pose."""
    bank = strips.inks(rgb)
    valid = np.isfinite(z) & (z > 0) & (z < far*.999)
    banks = []
    for side in (0, 1):
        anchors = []
        for j in range(13):
            patch = strips.bank_patch(valid & (bank == j+side*13))
            anchor = np.zeros(z.shape, bool)
            anchor[tuple(patch.T)] = True
            anchors.append(anchor)
        banks.append(anchors)
    return bank, valid, banks, strips.strips(banks, z.shape)


def plane(z, support, domain):
    """Inverse depth is affine in image position on a planar surface."""
    y, x = np.nonzero(support)
    if len(x) < 16:
        return None, None
    a = np.column_stack((x, y, np.ones_like(x)))
    values = z[support].astype(float)
    coeff, _, rank, _ = np.linalg.lstsq(a, 1/values, rcond=None)
    if rank != 3 or np.any(a@coeff <= 0):
        return None, None
    error = float(np.percentile(abs(1/(a@coeff)-values), 95)*1000)
    y, x = np.nonzero(domain)
    inverse = x*coeff[0]+y*coeff[1]+coeff[2]
    if np.any(inverse <= 0) or not np.isfinite(inverse).all():
        return None, error
    front = np.full_like(z, np.nan, dtype=float)
    front[domain] = 1/inverse
    return front, error


def spanning(mask, core, left, right):
    """Four-connected component with a resolved core and contact at both shores."""
    labels, _ = ndimage.label(mask)
    ids = set(np.unique(labels[core]))-{0}
    for shore in (left, right):
        ids &= set(np.unique(labels[ndimage.binary_dilation(shore)]))
    return np.isin(labels, list(ids))


def row_evidence(j, rgb, z, bank, cap, face, valid, banks, owner):
    dom = owner == j
    blank = np.zeros(z.shape, bool)
    record = dict(row=j, status='UNKNOWN', reason='missing strip or bank')
    current = [side[j] for side in banks]
    if not dom.any() or any(not a.any() for a in current):
        return record, blank
    support = current[0] | current[1]
    front, residual = plane(z, support, dom)
    record['fit_p95_mm'] = residual
    if front is None or residual > .10:
        record['reason'] = 'bank plane fit'
        return record, blank
    near = dom & valid & (z >= z[support].min()-.001) & (z <= z[support].max()+.001)
    codes = [(bank == j+13*s) | np.isin(cap, (2*j+s, 2*j+2+s)) for s in range(2)]
    shore = [near & codes[s] for s in (0, 1)]
    if not all(a.any() for a in shore):
        record['reason'] = 'missing shore'
        return record, blank
    faces = [near & (face == 2*j+s) for s in (0, 1)]
    seen = [bool((face == 2*j+s).any()) for s in (0, 1)]
    allowed = shore[0] | shore[1] | faces[0] | faces[1]
    y, x = np.nonzero(dom)
    window = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    edges = strips.edge_graph(valid[window], z[window], .001)
    left, right = np.zeros_like(dom), np.zeros_like(dom)
    for reachable, seed in zip((left, right), shore):
        reachable[window] = strips.grow(seed[window], allowed[window], edges)
    bridge = left & right
    linked = [bool(strips.block(f & (left | right)).any()) for f in faces]
    unprinted = (bank < 0) & (cap < 0) & (face < 0)
    relief = (z-front)*1000
    wall = color(rgb, RIM) & dom & valid & unprinted
    deep = dom & valid & unprinted & (z > z[support].max()+.002)
    exposed = wall | deep
    strong = (wall & (relief >= .10) & (relief <= .80)) | (deep & (relief > .10))
    core = ndimage.binary_erosion(strong, structure=strips.FOOTPRINT)
    witness = spanning(exposed, core, *shore)
    foreign = dom & (~valid | (unprinted & ~exposed & ~color(rgb, SKIN)))
    record.update(face_seen=seen, linked=linked, bridge=bool(bridge.any()),
                  foreign_px=int(foreign.sum()), wall_px=int(wall.sum()), deep_px=int(deep.sum()),
                  core_px=int(core.sum()), spanning_px=int(witness.sum()))
    if foreign.any():
        record['reason'] = 'invalid or foreign sample'
    elif all(strips.block(f & bridge).any() for f in faces):
        record.update(status='INTACT', reason='')
    elif sum(seen) == 1 and any(linked) and core.any():
        record.update(status='PARTIAL', reason='')
    elif any(seen):
        record['reason'] = 'visible face without certificate'
    elif bridge.any():
        record['reason'] = 'shallow bridge'
    elif not core.any():
        record['reason'] = 'no resolved recess'
    elif not witness.any():
        record['reason'] = 'no bilateral component'
    else:
        record.update(status='OPEN', reason='')
        return record, witness
    return record, blank


def measure(rgb, z, far):
    if (z.ndim != 2 or rgb.shape != z.shape+(3,) or rgb.dtype != np.uint8
            or z.dtype.kind != 'f' or not np.isfinite(far) or far <= 0):
        raise ValueError('invalid RGB-D format')
    bank, valid, banks, owner = grid(rgb, z, far)
    cap, face = strips.decode(rgb)
    rows, masks = zip(*(row_evidence(j, rgb, z, bank, cap, face, valid, banks, owner)
                        for j in range(5)), strict=True)
    labels, _ = ndimage.label(np.logical_or.reduce(masks[:3]))
    common = set.intersection(*(set(np.unique(labels[m]))-{0} for m in masks[:3]))
    states = [r['status'] for r in rows]
    return dict(states=states, rows=list(rows), continuous=bool(common),
                candidate=bool(common and states == ['OPEN']*3+['INTACT']*2))
