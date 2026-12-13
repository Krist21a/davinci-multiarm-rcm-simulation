"""Handle a crease in a printed bank without changing held-out error or wall limits."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase3_repeat_reserve as repeat
from phase3_repeat_reserve import ROOT, base, camera, check, optics
import phase3_wall_path as paths
from phase3_wall_path import split, wall

SPEC = ROOT/'config/task/phase3_reserve_third_v3.json'
plane = split.diagnosis.fit


def fit(z, mask, even, domain):
    record, model = plane(z, mask, even, domain)
    if model is not None or record['error_p95_mm'] is None:
        return record, model
    # Use training samples alone to locate the fold. Both facets are affine
    # in inverse depth and must agree along the fitted line.
    y, x = np.nonzero(mask & even)
    points = np.column_stack((x, y))
    center = points.mean(0)
    points = points-center
    A = np.column_stack((points, np.ones(len(x))))
    values = 1/z[y, x].astype(float)
    best = None
    for angle in np.deg2rad(np.arange(0, 180, 3)):
        normal = np.array([np.cos(angle), np.sin(angle)])
        projection = points@normal
        for cut in np.percentile(projection, np.arange(20, 81, 5)):
            if min((projection < cut).sum(), (projection >= cut).sum()) < 8:
                continue
            basis = np.column_stack((A, np.maximum(0, projection-cut)))
            coeff, _, rank, _ = np.linalg.lstsq(basis, values, rcond=None)
            loss = np.linalg.norm(basis@coeff-values)
            if rank == 4 and (best is None or loss < best[0]):
                best = loss, normal, cut, coeff
    if best is None:
        return record, None
    _, normal, cut, coeff = best
    y, x = np.nonzero(domain)
    uv = np.column_stack((x, y))-center
    inverse = uv@coeff[:2]+coeff[2]+coeff[3]*np.maximum(0, uv@normal-cut)
    if not np.isfinite(inverse).all() or inverse.min() <= 0:
        return record, None
    candidate = np.full(z.shape, np.nan)
    candidate[y, x] = 1/inverse
    test = mask & ~even
    error = float(np.percentile(abs(candidate[test]-z[test])*1000, 95))
    result = dict(record, planar_p95_mm=record['error_p95_mm'], error_p95_mm=error, passed=error <= .10)
    return result, candidate if result['passed'] else None


def screen(root, out):
    spec = base.load(SPEC)
    files = SPEC, Path(__file__), Path(repeat.__file__), Path(paths.__file__), Path(wall.__file__), Path(split.__file__)
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    rows = []
    with patch.object(wall, 'transverse', paths.spanning_path), patch.object(split.diagnosis, 'fit', fit):
        for folder, mode, data in repeat.inputs(root, spec):
            for name in ('010_review', '014_review'):
                if name not in data['receipts']:
                    continue
                with camera.file_for(folder, name, data['captures'][name]) as f:
                    args = f['rgb'], f['depth'], float(f['far']), 7
                verdict = wall.evaluate(*args)
                expected = name == '014_review'
                tests = {}
                if expected:
                    tests = {tag: wall.negative(*args, 6, tag) for tag in ('unprinted', 'invalid', 'flat', 'occluded')}
                rec = verdict['rows'][6]
                rows.append(dict(mode=mode, name=folder.name, frame=name, expected=expected,
                                 accepted=verdict['candidate'], states=verdict['states'], last=rec, tests=tests))
                print(mode, folder.name, name, verdict['states'], rec['reason'], tests, flush=True)
    passed = (len(rows) == 6 and sum(r['expected'] for r in rows) == 2
              and all(r['expected'] == r['accepted'] and all(r['tests'].values()) for r in rows))
    base.write(out/'summary.json', dict(registration_sha256=base.sha256(out/'registration.json'),
                                        trials=rows, passed=passed))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    screen(args.root, args.out)
