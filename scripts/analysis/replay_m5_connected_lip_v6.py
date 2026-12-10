"""Compare the depth-connected lip reader on the registered closed-look exposures."""
import argparse
from pathlib import Path

import numpy as np

from audit_m5_apex_residual_v5 import COMPARISON, REVIEW, ROOT, exposures, read, sha, write
from m5_connected_lip_v6 import measure

PLAN = ROOT/'config/task/m5_connected_lip_v6.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    here = Path(__file__).resolve()
    paths = (PLAN, here, here.with_name('audit_m5_apex_residual_v5.py'),
             REVIEW/'decision.json', COMPARISON/'registration.json', COMPARISON/'decision.json',
             *(ROOT/'scripts/vision'/f for f in ('m5_connected_lip_v6.py', 'cut_perception.py',
                                                'material_coordinate.py', 'row9_terminal.py')))
    write(args.out/'registration.json', dict(protocol=read(PLAN), sources={
        p.relative_to(ROOT).as_posix(): sha(p) for p in paths}))
    results = {}
    for name, img, dep, depth_key, focal_key, estimate, sigma in exposures(args.review_dir):
        with np.load(img, allow_pickle=False) as f:
            depth = f[depth_key] if dep is None else np.load(dep, allow_pickle=False)
            result = measure(f['rgb'], depth, f['cam_R'], f['cam_t'], f[focal_key].item(),
                             estimate, sigma=sigma, far=f['far'].item() if 'far' in f else .3)
        results[name] = dict(image_sha256=sha(img), depth_sha256=sha(dep) if dep else None,
                             sigma_m=sigma, **result)
    optical = args.out/'optical.json'
    write(optical, results)
    positive = ('review_035', 'nominal_31', 'nominal_32')
    negative = ('same_view_0', 'same_view_1')
    if set(results) != set(positive+negative):
        raise ValueError('registered frame inventory changed')
    previous = ROOT/'validation/task/m5_apex_residual_v5/decision.json'
    old = read(previous)
    if sha(previous.with_name('optical.json')) != old['optical_sha256']:
        raise ValueError('prior optical report changed')
    passed = (all(results[k]['status']=='ROW9_MATCH' for k in positive)
              and all(results[k]['status']=='BELOW' for k in negative))
    write(args.out/'decision.json', dict(optical_sha256=sha(optical), baseline_sha256=sha(previous),
                                         baseline=old['verdicts'], passed=passed, authorizes_motion=False,
                                         positives={k: results[k]['status'] for k in positive},
                                         negatives={k: results[k]['status'] for k in negative}))
    print({k: (r['status'], r['reason']) for k, r in results.items()}, flush=True)
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
