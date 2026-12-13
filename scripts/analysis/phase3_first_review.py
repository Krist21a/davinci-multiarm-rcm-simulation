"""Read-only spatial attribution of first-cut UNKNOWN receipts. No new verdicts."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from verify_phase3_marker_first_cut import base, camera, check, optics
import m5_v3_corridor_v5 as full
import m5_v4_frontier_v1 as frontier

ROOT = optics.ROOT
SPEC = ROOT/'config/task/phase3_first_review_v1.json'
PRIOR = ROOT/'validation/task/phase3_marker_first_cut_v1/summary.json'


def classify(rgb, good, blank, mask):
    def close(color):
        return (np.abs(rgb.astype(int)-np.rint(255*np.array(color))) <= 1).all(axis=-1)
    rim = close((.62, .24, .29))
    sheet = close((.86, .42, .48))
    labels = np.select([~good, ~blank, rim, sheet], [0, 1, 2, 3], default=4)
    counts = np.bincount(labels[mask], minlength=5)
    return dict(zip(('invalid', 'print', 'rim', 'sheet', 'other'), map(int, counts), strict=True))


def inspect(rgb, depth, far):
    """Record the exact input of read_strip without modifying its output."""
    y, x = np.nonzero(full.inks(rgb) >= 0)
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    original, recorded = full.read_strip, []

    def observe(j, owners, bank, cap, face, z, good, sigma, edges, seen, banks, attached):
        row, witness = original(j, owners, bank, cap, face, z, good, sigma, edges, seen, banks, attached)
        if j < 5:
            domain = owners == j
            samples = z[banks[0][j] | banks[1][j]]
            near = good & (z >= samples.min()-.001) & (z <= samples.max()+.001)
            blank = (bank < 0) & (cap < 0) & (face < 0)
            deep = good & domain & blank & (z > samples.max()+.002)
            codes = [(bank == j+13*s) | np.isin(cap, [2*j+s, 2*j+2+s]) for s in (0, 1)]
            attached_here = (attached[0] & codes[0]) | (attached[1] & codes[1])
            shallow = near & (attached_here | (face == 2*j) | (face == 2*j+1))
            adjacent = (attached[0] | attached[1]) & ~(codes[0] | codes[1])
            mask = domain & ~(shallow | deep | adjacent)
            counts = classify(rgb[roi], good, blank, mask)
            check(sum(counts.values()) == row['unexplained_pixels'] == int(mask.sum())
                  and int(witness.sum()) == row['through_pixels'], 'reader mismatch')
            recorded.append(dict(row=j, status=row['status'], cause=row['reason'],
                                 unexplained=int(mask.sum()), categories=counts, deep=int(deep.sum()),
                                 through=int(witness.sum()), face_seen=bool(seen)))
        return row, witness

    with patch.object(full, 'read_strip', observe):
        measured = full.measure(rgb, depth, far=far, sigma=0.)
    front = frontier.measure(rgb, depth, far=far, sigma=0., prefix=0)
    result = camera.receipt(SimpleNamespace(rgb=rgb, depth=depth, far=far), 0, 0.)
    check(result == (measured['verdict'], measured['prefix_mm']) == (front['verdict'], front['prefix_mm'])
          and len(recorded) == 5, 'review disagreement')
    return measured, front['reason'], recorded


def verify(root, out):
    plan = base.load(SPEC)
    ref = base.load(optics.verify(PRIOR, plan['first_cut_sha256']))
    paths = (SPEC, PRIOR, Path(__file__), Path(full.__file__), Path(frontier.__file__))
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=plan, sources={p.name: base.sha256(p) for p in paths}))
    results = []
    for case in ref['cases']:
        folder = root/case['name']
        d = base.load(optics.verify(folder/'run.json', case['run_sha256']))
        meta = d['captures']['006_review']
        with camera.file_for(folder, '006_review', meta) as z:
            measured, reason, rows = inspect(z['rgb'], z['depth'], float(z['far']))
        check(measured == meta['optical'] and measured['verdict'] == 'UNKNOWN', 'changed primary evidence')
        results.append(dict(name=case['name'], frame_sha256=meta['sha256'], rows=rows,
                            full=measured['reason'], frontier=reason))
    result = dict(id=plan['id'], registration_sha256=base.sha256(out/'registration.json'), cases=results)
    base.write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for case in verify(args.root, args.out)['cases']:
        print(case['name'], [(r['row'], r['deep'], r['categories']) for r in case['rows'][:3]])
