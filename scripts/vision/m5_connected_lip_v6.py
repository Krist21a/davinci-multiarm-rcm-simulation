"""Trace same-frame optical banks to a common visible gap. Not a motion permit."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

import cut_perception as cp
import material_coordinate as mc
import row9_terminal as row9


def edges():
    return ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))


def depth_ids(allowed, z, step):
    ids = np.full(z.shape, -1, dtype=int)
    n = int(allowed.sum())
    ids[allowed] = np.arange(n)
    source, target = [], []
    for a, b in edges():
        ok = allowed[a] & allowed[b] & (abs(z[a]-z[b]) <= step)
        source.extend(ids[a][ok])
        target.extend(ids[b][ok])
    graph = sparse.coo_matrix((np.ones(len(source), np.uint8), (source, target)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    ids[allowed] = labels
    return ids


def find_bank(side, sheet, z, along, across, measured_along, step, pairs, gap_ids):
    outer = (side*pairs['across'] >= mc.BANK_INNER_M) & (side*pairs['across'] <= mc.BANK_OUTER_M)
    region = dict(outer_pairs=int(outer.sum()), anchored_components=0, near_pairs=0, lip_counts={})
    if outer.sum() < mc.MIN_PAIRS:
        return region, {}
    anchor = float(np.median(pairs['along'][outer]))
    allowed = (sheet & (side*across > 0) & (side*across <= mc.BANK_OUTER_M)
               & (abs(along-anchor) <= .0025))
    component = depth_ids(allowed, z, step)
    i, j = component.ravel()[pairs['first']], component.ravel()[pairs['second']]
    labels, counts = np.unique(i[outer & (i == j) & (i >= 0)], return_counts=True)
    supported = labels[counts >= mc.MIN_PAIRS]
    region['anchored_components'] = len(supported)
    if len(supported) != 1:
        return region, {}
    label = supported[0]
    bank = component == label
    near = ((i == label) & (j == label) & (side*pairs['measured_across'] > 0)
            & (side*pairs['measured_across'] <= row9.BANK_M))
    region['near_pairs'] = int(near.sum())
    if near.any():
        region['row9_along_mm'] = float(1000*np.median(pairs['measured_along'][near]))
    groups = {}
    for a, b in edges():
        for p, q in ((a, b), (b, a)):
            hit = (bank[p] & (side*across[p] > side*across[q]) & (gap_ids[q] > 0)
                   & (side*across[p] <= row9.BANK_M)
                   & (z[q]-z[p] > max(mc.DEPTH_EVIDENCE_M, step)))
            y, x = np.nonzero(hit)
            # Slices change either the starting row or column, but never the step.
            y += p[0].start or 0
            x += p[1].start or 0
            for label_id, yy, xx in zip(gap_ids[q][hit], y, x, strict=True):
                groups.setdefault(int(label_id), set()).add((int(yy), int(xx)))
    region['lip_counts'] = {str(key): len(pts) for key, pts in sorted(groups.items())}
    depths = {key: np.array([measured_along[y, x] for y, x in pts])
              for key, pts in groups.items() if len(pts) >= row9.MIN_BANK_PAIRS}
    return region, depths


def measure(rgb, depth, R, t, focal, estimate, *, sigma, far=.3):
    estimate = estimate or {}
    cut, tissue = estimate.get('cut') or {}, estimate.get('tissue') or {}
    abstain = dict(status='UNKNOWN', reason='missing direct slit or optical tool')
    if (not cut.get('front_valid') or cut.get('mode') not in ('slit', 'bank_slit')
            or (cut.get('slit_px') or 0) < row9.MIN_SLIT_PX or not tissue.get('valid')
            or not (estimate.get('scissors') or {}).get('valid')):
        return abstain
    im, z, R, t = (np.asarray(v, dtype=float) for v in (rgb, depth, R, t))
    if (z.ndim != 2 or im.shape != (*z.shape, 3) or R.shape != (3, 3) or t.shape != (3,)
            or not np.isfinite([focal, sigma, far]).all() or min(focal, far) <= 0 or sigma < 0):
        return dict(abstain, reason='invalid exposure format')
    front, center = (R.T @ (np.asarray(p)-t) for p in (cut['front'], tissue['centroid']))
    axis, normal = (R.T @ np.asarray(p) for p in (cut['direction'], tissue['normal']))
    lateral = np.cross(normal, axis)
    if (not np.isfinite([front, center, axis, normal]).all() or not 0 < front[2] < far
            or np.linalg.norm(lateral) < 1e-8):
        return dict(abstain, reason='invalid optical geometry')
    lateral /= np.linalg.norm(lateral)
    h, w = z.shape
    model = cp.CutPerception(w, h, focal, far, (0, 0, 0))
    along, across, _ = model._plane_coords(center, normal, axis, lateral)
    along -= (front-center) @ axis
    across -= (front-center) @ lateral
    y, x = np.indices(z.shape)
    rays = np.stack(((w/2-x)/focal, (h/2-y)/focal, np.ones(z.shape)), axis=-1)
    measured_along = (rays @ axis)*z-front@axis
    measured_across = (rays @ lateral)*z-front@lateral
    valid = np.isfinite(z) & (z > 0) & (z <= np.float32(far))
    pink = cp._sheet_mask(im)
    sheet = pink & valid
    step = .0005+3*sigma
    ink = np.full(z.shape, -1, np.int8)
    for k, color in enumerate(mc.COLORS):
        ink[sheet & (np.linalg.norm(im-255*np.asarray(color), axis=-1) <= mc.COLOR_TOL)] = k
    linear = np.arange(z.size).reshape(z.shape)
    points = {k: [] for k in ('across', 'along', 'measured_across', 'measured_along', 'first', 'second')}
    for a, b in edges():
        asc = along[a] < along[b]
        hit = ((np.where(asc, ink[a], ink[b]) == 2) & (np.where(asc, ink[b], ink[a]) == 3)
               & (abs(z[a]-z[b]) <= step))
        for name, values in zip(('across', 'along', 'measured_across', 'measured_along'),
                                (across, along, measured_across, measured_along), strict=True):
            points[name].append((values[a][hit]+values[b][hit])/2)
        points['first'].append(linear[a][hit])
        points['second'].append(linear[b][hit])
    points = {k: np.concatenate(value) for k, value in points.items()}
    around = (abs(points['across']) >= mc.BANK_INNER_M) & (abs(points['across']) <= mc.BANK_OUTER_M)
    if not around.any():
        return dict(abstain, reason='no measured outer row-9 seed')
    low, high = np.min(points['along'][around])-.0025, np.max(points['along'][around])+.0025
    gap_ids, _ = ndimage.label(~pink & valid & (abs(across) <= row9.BANK_M)
                               & (along >= low) & (along <= high))
    banks, hits = zip(*(find_bank(s, sheet, z, along, across, measured_along, step, points, gap_ids)
                        for s in (-1, 1)))
    shared = set(hits[0]) & set(hits[1])
    info = dict(abstain, banks=banks, shared_gaps=len(shared))
    if any(bank['anchored_components'] != 1 for bank in banks):
        return dict(info, reason='missing or ambiguous depth-connected material bank')
    if len(shared) != 1:
        return dict(info, reason='no unique common deep background opening')
    if any(bank['near_pairs'] < row9.MIN_BANK_PAIRS for bank in banks):
        return dict(info, reason='missing depth-connected near-lip row-9 transitions')
    gap, = shared
    for bank, by_gap in zip(banks, hits, strict=True):
        end = 1000*float(np.median(np.sort(by_gap[gap])[-row9.MIN_BANK_PAIRS:]))
        bank.update(gap_end_along_mm=end, offset_mm=bank['row9_along_mm']-end)
    offsets = [b['offset_mm'] for b in banks]
    if all(abs(d) <= 1000*row9.LIMIT_M for d in offsets):
        return dict(info, status='ROW9_MATCH', reason='')
    if all(d > 1000*row9.LIMIT_M for d in offsets):
        return dict(info, status='BELOW', reason='')
    return dict(info, reason='bank observations disagree or opening extends beyond row 9')
