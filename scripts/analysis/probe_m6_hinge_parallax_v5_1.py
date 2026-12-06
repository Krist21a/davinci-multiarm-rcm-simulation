"""Persistent-occlusion probe with visible-pixel association of sensor-edge foreground."""
import argparse
from pathlib import Path
from unittest.mock import patch

import probe_m6_hinge_parallax_v5 as harness
import m6_hinge_parallax_v5_1 as optical

ROOT = harness.ROOT
AMENDMENT = ROOT/'config/task/m6_hinge_parallax_probe_v5_1.json'
FAILED = ROOT/'validation/task/m6_hinge_parallax_probe_v5'
parent_sources = harness.sources
check, load, sha256, verify = harness.check, harness.load, harness.sha256, harness.verify


def sources():
    spec, plan, pins, run = parent_sources()
    amendment = load(AMENDMENT)
    old = load(verify(FAILED/'preflight.json', amendment['failed_v5_preflight_sha256']))
    check(not old['passed'] and old['registration_sha256']==sha256(FAILED/'registration.json'),
          'unbound failed v5 preflight')
    spec.update(amendment)
    plan.update(id=spec['id'], probe=spec)
    for p in (Path(__file__).resolve(), AMENDMENT, Path(optical.__file__),
              ROOT/'scripts/tests/test_m6_hinge_parallax_v5_1.py',
              FAILED/'preflight.json', FAILED/'registration.json'):
        pins[p.relative_to(ROOT).as_posix()] = sha256(p)
    return spec, plan, pins, run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    harness.prior.base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24763)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--launch-simulator', type=Path)
    args = parser.parse_args()
    with patch.multiple(harness, sources=sources, v5=optical):
        passed = harness.live(args) if args.launch_simulator else harness.preflight(args.out)
    raise SystemExit(0 if passed else 1)
