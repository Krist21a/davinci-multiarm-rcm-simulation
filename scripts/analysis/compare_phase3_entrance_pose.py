"""Run the registered endpoint comparison with the actual 3 x 4 support pose layout."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import compare_phase3_entrance_cut as previous
from compare_phase3_entrance_cut import base, check, trajectory

SOURCE_SHA256 = '5e1251077e055887b5465b9c8868b9a8090b1e53b574691e577f58464128e639'
original_plan = previous.registration


def registration(summary):
    plan = original_plan(summary)
    check(plan['script_sha256'] == SOURCE_SHA256, 'different comparison procedure')
    plan.update(id='phase3_entrance_comparison_v2', adapter_sha256=base.sha256(Path(__file__)))
    plan['protocol'].append(
        'The first offline comparison stopped before writing scores. The stored TCP trajectories are '
        'two 3x4 object-to-world transforms per step. Compare all entries for exact equality, report '
        'changed orientation steps separately, and use only the translation column for distances in mm. '
        'Leave the point trajectories, exposure tests and registered pairs unchanged.')
    return plan


def compare_motion(x, y):
    if x.shape == y.shape == (294, 14, 24, 3):
        return trajectory(x, y)
    check(x.shape == y.shape == (294, 2, 3, 4) and np.isfinite(x).all() and np.isfinite(y).all(),
          'unexpected TCP pose layout')
    result = trajectory(x[..., 3], y[..., 3])
    changed = (x[..., :3] != y[..., :3]).any(axis=(1, 2, 3))
    result.update(rotation_changed_steps=int(changed.sum()), equal=np.array_equal(x, y))
    return result


def verify(bites, controls, summary, out):
    with patch.object(previous, 'registration', registration), patch.object(previous, 'trajectory', compare_motion):
        return previous.verify(bites, controls, summary, out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bites', type=Path)
    p.add_argument('controls', type=Path)
    p.add_argument('--summary', type=Path, default=previous.SUMMARY)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    for case in verify(args.bites, args.controls, args.summary, args.out)['cases']:
        print(case['source'], case.get('changed_rgb_px'), case.get('changed_depth_px'))
