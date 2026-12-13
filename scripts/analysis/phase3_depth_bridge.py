"""Compare image-only references for resolving a curved seam between two independently fitted banks."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_five_rows as five
from run_phase3_five_rows import ROOT, base, check, optics, reader, split

SPEC = ROOT/'config/task/phase3_depth_bridge_v1.json'
PRIOR = ROOT/'validation/task/phase3_five_rows_v1/summary.json'


def fit(z, banks, owner, j, method):
    domain = owner == j
    even = np.indices(z.shape).sum(axis=0) % 2 == 0
    fits, models = zip(*(split.diagnosis.fit(z, side[j] & domain, even, domain) for side in banks))
    if any(m is None for m in models):
        return (None, None), fits
    y, x = np.nonzero(domain)
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    distances, values = [], []
    for side, model in zip(banks, models, strict=True):
        d, nearest = ndimage.distance_transform_edt(~(side[j] & domain)[roi], return_indices=True)
        distances.append(d)
        values.append(model[roi][tuple(nearest)] if method == 'inboard' else model[roi])
    a, b = distances
    check(method in ('near', 'blend', 'inboard') and np.all(a+b > 0), 'ambiguous bank support')
    w = (a < b).astype(float) if method == 'near' else b/(a+b)
    front = np.full(z.shape, np.nan)
    front[roi] = 1/(w/values[0]+(1-w)/values[1])
    return (front, max(f['error_p95_mm'] for f in fits)), fits


def measure(rgb, depth, far, target, method):
    with patch.object(split, 'local', lambda *args: fit(*args, method)):
        return five.evaluate(rgb, depth, far, target)


def assess(rgb, z, far, method):
    result = measure(rgb, z, far, 5, method)
    raw, full = rgb, z
    rgb, z = split.screen.crop(raw, full)
    _, _, banks, owner = reader.grid(rgb, z, far)
    rim = reader.color(rgb, reader.RIM)
    checks = []
    for j in (3, 4):
        mask = owner == j
        (plane, _), _ = fit(z, banks, owner, j, method)
        relief = (z-plane)[mask & rim]*1000 if plane is not None else np.array([])
        no_color, invalid = raw.copy(), full.copy()
        roi_color, roi_depth = split.screen.crop(no_color, invalid)
        roi_color[mask & rim] = reader.SKIN
        roi_depth[mask] = np.nan
        record = result['rows'][j]
        checks.append(dict(row=j, core=record.get('core_px', 0), reason=record['reason'],
                           relief_mm=np.percentile(relief, [5, 50, 95]).tolist() if relief.size else None,
                           color_refused=not measure(no_color, full, far, 5, method)['candidate'],
                           depth_refused=not measure(raw, invalid, far, 5, method)['candidate']))
    return dict(positive=result['candidate'], states=result['states'], checks=checks)


def screen(root, out):
    spec = base.load(SPEC)
    prior = base.load(optics.verify(PRIOR, spec['input_sha256']))
    check(prior['confirmed'] == 0 and base.sha256(root/'registration.json') == prior['registration_sha256'],
          'wrong failed batch')
    out.mkdir(parents=True, exist_ok=False)
    files = SPEC, PRIOR, Path(__file__), Path(five.__file__), Path(split.__file__), Path(reader.__file__)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    frames = []
    for case in prior['cases']:
        folder = root/case['name']
        data = base.load(optics.verify(folder/'run.json', case['run_sha256']))
        for k in data['receipts']:
            if k == '002_review':
                continue
            with five.align.camera.file_for(folder, k, data['captures'][k]) as f:
                frames.append((k, f['rgb'], f['depth'], float(f['far'])))
    check([a for a, *_ in frames] == ['006_review', '010_review', '006_review'], 'changed frames')
    trials = []
    for method in spec['estimators']:
        record = assess(*frames[1][1:], method)
        refusals = [not measure(*frames[i][1:], 5, method)['candidate'] for i in (0, 2)]
        passed = record['positive'] and all(refusals) and all(
            e['color_refused'] and e['depth_refused'] for e in record['checks'])
        trials.append(dict(method=method, **record, refused=refusals, passed=passed))
        print(method, record['states'], passed, flush=True)
    base.write(out/'summary.json', dict(registration_sha256=base.sha256(out/'registration.json'), trials=trials,
               selected=next((r['method'] for r in trials if r['passed']), None)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    screen(args.root, args.out)
