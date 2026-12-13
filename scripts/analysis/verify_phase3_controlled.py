"""Recalculate the tighter rate limit, then audit the matched optical series."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_controlled as run
from run_phase3_controlled import approach, base, check, crease, policy
import verify_phase3_halted as halted


def verify(root, path):
    batch, refs = run.registration(path)
    cap = batch['series']['unload_cap_mm']
    original = policy.step_limit

    def rate(normal, limited, resumed, support, request):
        value = original(normal, limited, resumed, support, request)
        return cap if request < 0 and value > cap else value

    with patch.object(approach, 'registration', return_value=(batch, refs)), \
            patch.object(crease.split.diagnosis, 'fit', crease.fit), patch.object(policy, 'step_limit', rate):
        doc = halted.verify(root, path)
    check(len({r['controller_sha256'] for r in doc['cases']}) == 1, 'mixed simulation code')
    for case in doc['cases']:
        folder = root/case['mode']/case['name']
        r = base.load(folder/'result.json')
        negative = [d for d in r['decisions'] if d['request_mm'] < 0]
        check(all(d['step_limit_mm'] <= cap and -cap-1e-12 <= d['delta_mm'] <= 0 for d in negative),
              'unloading exceeded bound')
        case['max_unload_mm'] = max([-d['delta_mm'] for d in negative]+[0.])
    doc['control_verifier_sha256'] = base.sha256(Path(__file__))
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root, args.protocol))
