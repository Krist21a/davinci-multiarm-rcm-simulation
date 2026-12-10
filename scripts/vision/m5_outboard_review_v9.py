"""Detect physically separated optical stations; only near lips can witness a gap."""
from itertools import product

import numpy as np

from m5_retained_print_v7 import OPAQUE, _aperture, _contacts, _sheet_mask, _station, decode

COLUMNS = (6, 9, 14, 18)


def decode_outboard(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    gi = np.rint((g-16)/10).astype(np.int16)
    bi = np.rint((b-98)/14).astype(np.int16)
    code = 8*bi+gi
    match = ((abs(r-230) <= 3) & (0 <= gi) & (gi < 8) & (0 <= code) & (code < 52)
             & (abs(g-16-10*gi) <= 3) & (abs(b-98-14*bi) <= 3))
    return np.where(match, code, -1)


def measure(im, z, f, far, base):
    result = dict(status='UNKNOWN', local_mm=None, prefix_mm=None, motion_authorized=False)
    if 'openings' not in base:
        return dict(result, reason='no usable inboard print or depth')
    inner, outer = decode(im), decode_outboard(im)
    if np.any((inner >= 0) & (outer >= 0)):
        return dict(result, reason='conflicting material code')
    ys, xs = np.nonzero((inner >= 0) | (outer >= 0))
    if not len(xs):
        return dict(result, reason='no decoded material')
    roi = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    pp = np.array([im.shape[1]/2-xs.min(), im.shape[0]/2-ys.min()])
    stem = _sheet_mask(im[roi].astype(np.float32)) | (outer[roi] >= 0) | (inner[roi] >= 0)
    inner, outer, z = inner[roi], outer[roi], z[roi]
    lab = np.where(stem & (inner < 0), OPAQUE, inner)
    # Remap only outboard ink to the four-sector convention used by _station.
    # Keep this raster separate: the gap detector must never see outer ink as a lip.
    outer_station_lanes = np.array([0, 1, 6, 7])
    ring = np.where(outer >= 0, 8*(outer//4)+outer_station_lanes[outer % 4], -1)
    sources = ((lab, ((0, 9), (6, 14))), (ring, ((0, 6), (6, 18))))
    stations = {}
    for labels, candidates in sources:
        contacts = _contacts(labels, z, far)
        for j, (lane, col) in product(range(1, 13), candidates):
            observed = _station(labels, z, contacts, j, lane, pp, f, far)
            if observed is not None:
                stations[j, col] = observed
    strips = {}
    positive, conflict = set(), set()
    for j in range(1, 12):
        trials = []
        for left, right in product((6, 9), (14, 18)):
            if any((r, c) not in stations for r, c in product((j, j+1), (left, right))):
                continue
            if base['openings'][j] == 'visible central ink':
                evidence = 'visible central ink'
            else:
                bracket = {(r, slot): stations[r, c]
                           for r in (j, j+1) for slot, c in ((9, left), (14, right))}
                evidence = _aperture(lab, z, j, bracket, far)
            trials.append(dict(left_col=left, right_col=right, evidence=evidence))
        strips[j] = trials
        if trials and all(t['evidence'] == 'through' for t in trials):
            positive.add(j)
        elif any(t['evidence'] == 'through' for t in trials):
            conflict.add(j)
    covered = {v['row'] for v in base.get('central_faces', [])}
    intact = set(base.get('intact_face_pairs', []))
    result.update(station_rows={str(c): [j for j in range(1, 13) if (j, c) in stations] for c in COLUMNS},
                  outer_ink_pixels=np.bincount(outer[outer >= 0], minlength=52).reshape(13, 4).tolist(),
                  brackets=strips, positive_open_rows=sorted(positive), disagreement_rows=sorted(conflict),
                  intact_face_pairs=sorted(intact))
    possible = [n for n in (8, 9, 10) if n-1 in positive and {n, n+1} <= intact
                and not any(r < n for r in covered) and not any(r >= n for r in positive)
                and not conflict]
    if len(possible) == 1:
        n, = possible
        return dict(result, status='LOCAL_BELOW' if n == 8 else 'LOCAL_TARGET', local_mm=n,
                    reason='local transition only; no proven continuous prefix')
    return dict(result, reason='no unique bilateral open-to-intact transition')
