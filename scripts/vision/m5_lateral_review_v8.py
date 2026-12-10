"""Check redundant retained stations without joining observations across views."""
import itertools

import numpy as np

from m5_retained_print_v7 import OPAQUE, _aperture, _contacts, _sheet_mask, _station, decode


COLUMNS = ((0, 9), (1, 10), (5, 13), (6, 14))


def measure(rgb, depth, focal, far, base):
    """Run the v7 aperture rules for every complete physical lane pair."""
    info = dict(status='UNKNOWN', local_mm=None, prefix_mm=None, motion_authorized=False)
    ink = decode(rgb)
    y, x = np.nonzero(ink >= 0)
    if not len(x):
        return dict(info, reason='no decoded material')
    codes = np.bincount(ink[y, x], minlength=OPAQUE).reshape(13, 8)
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    lab, depth = ink[roi], depth[roi]
    pink = _sheet_mask(rgb[roi].astype(np.float32)) | (lab >= 0)
    lab = np.where(pink & (lab < 0), OPAQUE, lab)
    pp = np.array([rgb.shape[1]/2-x.min(), rgb.shape[0]/2-y.min()])
    contacts = _contacts(lab, depth, far)
    stations = {}
    for j, (lane, col) in itertools.product(range(1, 13), COLUMNS):
        loc = _station(lab, depth, contacts, j, lane, pp, focal, far)
        if loc is not None:
            stations[j, col] = loc
    pairs = {}
    positive, inconsistent = set(), set()
    for j in range(1, 12):
        trials = []
        for left, right in itertools.product((9, 10), (13, 14)):
            if not all((r, c) in stations for r, c in itertools.product((j, j+1), (left, right))):
                continue
            if base['openings'][j] == 'visible central ink':
                verdict = 'visible central ink'
            else:
                # _aperture takes nominal keys; the four locations are from the selected physical columns.
                bracket = {(r, slot): stations[r, c]
                           for r in (j, j+1) for slot, c in ((9, left), (14, right))}
                verdict = _aperture(lab, depth, j, bracket, far)
            trials.append(dict(left_col=left, right_col=right, evidence=verdict))
        pairs[j] = trials
        if trials and all(t['evidence'] == 'through' for t in trials):
            positive.add(j)
        if any(t['evidence'] == 'through' for t in trials) and j not in positive:
            inconsistent.add(j)
    front_faces = {f['row'] for f in base['central_faces']}
    complete_faces = set(base['intact_face_pairs'])
    candidates = [n for n in (8, 9, 10)
                  if n-1 in positive and {n, n+1} <= complete_faces
                  and not any(r < n for r in front_faces)
                  and not any(r >= n for r in positive)
                  and not inconsistent]
    info.update(sector_counts=codes[7:11].tolist(),
                station_rows={str(c): [j for j in range(1, 13) if (j, c) in stations] for _, c in COLUMNS},
                brackets=pairs, positive_open_rows=sorted(positive), disagreement_rows=sorted(inconsistent),
                intact_face_pairs=sorted(complete_faces))
    if len(candidates) != 1:
        return dict(info, reason='no unique bilateral open-to-intact transition')
    n, = candidates
    return dict(info, status='LOCAL_BELOW' if n == 8 else 'LOCAL_TARGET', local_mm=n,
                reason='local reading only; no proven causal prefix')
