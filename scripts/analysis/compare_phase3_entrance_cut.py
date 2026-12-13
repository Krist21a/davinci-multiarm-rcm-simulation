"""Descriptive comparison of the actual first-bite return and the matching exact-three control."""
import argparse
from pathlib import Path

import numpy as np

import verify_phase3_entrance_wall as entrance
from verify_phase3_entrance_wall import base, check, optics, run

SUMMARY = run.ROOT/'validation/task/phase3_entrance_wall_v1/summary.json'


def registration(summary):
    spec = base.load(run.SPEC)
    prior = base.load(optics.verify(run.SHADOW, spec['shadow_sha256']))
    doc = base.load(summary)
    check(doc['registration_sha256'] == optics.digest(run.registration()) and not doc['controller_authorized']
          and all(doc[k] == v for k, v in entrance.totals(doc['cases']).items()), 'unbound controls')
    targets = [r for r in doc['cases'] if r['mask'] == 63]
    check([r['source'] for r in targets] == [r['name'] for r in prior['cases']]
          and len(targets) == 5, 'different initial conditions')
    return dict(id='phase3_entrance_comparison_v1', script_sha256=base.sha256(Path(__file__)),
                shadow_sha256=spec['shadow_sha256'], entrance_sha256=base.sha256(summary),
                protocol=[
                    'Descriptive only. Report all five exact-three fixtures against the five prior native bites.',
                    'Compare complete 294-step sheet node and support TCP arrays in world coordinates. Report the '
                    'first different step and maximum Euclidean point discrepancy in mm, with no alignment.',
                    'Compare the returned 006_review sensor and clear fixture frame with no crop, tolerance, '
                    'resampling or color adjustment. Count unequal RGB pixels and unequal depth values. '
                    'Report exact array equality of camera extrinsics, focal length, far plane and cutter joints.',
                    'No control permission, support for other defects or change to any prior result.'],
                pairs=[dict(source=r['name'], bite=r['first'], control=c)
                       for r, c in zip(prior['cases'], targets, strict=True)])


def trajectory(x, y):
    check(x.shape == y.shape and len(x) == 294 and x.shape[-1] == 3
          and np.isfinite(x).all() and np.isfinite(y).all(), 'invalid trajectories')
    delta = np.linalg.norm((x-y).reshape(294, -1, 3), axis=-1)*1000
    changed = np.flatnonzero((x != y).reshape(294, -1).any(axis=1))
    return dict(first_different_step=int(changed[0]+1) if changed.size else None,
                changed_steps=int(changed.size), max_mm=float(delta.max()))


def compare(bites, controls, pair):
    name, first, control = pair['source'], pair['bite'], pair['control']
    a, b = bites/name, controls/control['name']
    if not control['acquired']:
        return dict(source=name, compared=False, error=control['error'])
    results = []
    for folder, case in ((a, first), (b, control)):
        r = base.load(optics.verify(folder/'result.json', case['result_sha256']))
        check(r['run_sha256'] == case['run_sha256'], 'different run')
        results.append(r)
    real = base.load(optics.verify(a/'run.json', first['run_sha256']))
    meta = real['captures']['006_review']
    check(meta['closed'] and meta['closures'] == 1 and not meta['alternate'], 'wrong return frame')
    row = dict(source=name, compared=True, actual_sha256=meta['sha256'],
               control_sha256=control['views']['clear']['sha256'])
    with np.load(optics.verify(a/'support.npz', results[0]['support_sha256']), allow_pickle=False) as x, \
            np.load(optics.verify(b/'support.npz', results[1]['support_sha256']), allow_pickle=False) as y:
        for field in ('nodes', 'tcp'):
            row[field] = trajectory(x[field], y[field])
    with entrance.camera.file_for(a, '006_review', meta) as x, \
            np.load(optics.verify(b/'clear/native_review.npz', row['control_sha256']), allow_pickle=False) as y:
        check(x['rgb'].shape == y['rgb'].shape == (1920, 2560, 3)
              and x['depth'].shape == y['depth'].shape == (1920, 2560), 'wrong resolution')
        row['equal'] = {k: np.array_equal(x[k], y[k]) for k in ('q', 'cam_R', 'cam_t', 'focal', 'far')}
        row['changed_rgb_px'] = int(np.any(x['rgb'] != y['rgb'], axis=2).sum())
        row['changed_depth_px'] = int(np.count_nonzero(x['depth'] != y['depth']))
    return row


def verify(bites, controls, summary, out):
    plan = registration(summary)
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', plan)
    cases = [compare(bites, controls, pair) for pair in plan['pairs']]
    doc = dict(id=plan['id'], registration_sha256=base.sha256(out/'registration.json'),
               cases=cases, controller_authorized=False)
    base.write(out/'summary.json', doc)
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bites', type=Path)
    p.add_argument('controls', type=Path)
    p.add_argument('--summary', type=Path, default=SUMMARY)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.bites, args.controls, args.summary, args.out)
    for case in result['cases']:
        print(case['source'], case.get('changed_rgb_px'), case.get('changed_depth_px'))
