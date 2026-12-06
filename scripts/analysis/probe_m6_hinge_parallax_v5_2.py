"""Qualify one final-step clearance policy without changing the live success criterion."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import probe_m6_hinge_parallax_v5_1 as prior
import m6_hinge_parallax_v5_2 as optical

ROOT, harness = prior.ROOT, prior.harness
AMENDMENT = ROOT/'config/task/m6_hinge_parallax_probe_v5_2.json'
PARENT = ROOT/'validation/task/m6_hinge_parallax_probe_v5_1'
CASE = harness.CASE
check, load, sha256, verify, write = harness.check, harness.load, harness.sha256, harness.verify, harness.write


def sources():
    spec, plan, pins, run = prior.sources()
    amendment = load(AMENDMENT)
    d = load(verify(PARENT/'decision.json', amendment['parent_decision_sha256']))
    previous = d['cases'][CASE]['gates']
    check(not d['passed'] and previous['mechanics_safe'] and previous['marker_reacquired']
          and not previous['no_threat_remaining'], 'unexpected scope of v5.1 result')
    spec.update(amendment)
    plan.update(id=spec['id'], probe=spec)
    for p in (AMENDMENT, Path(__file__).resolve(), Path(optical.__file__), PARENT/'decision.json',
              ROOT/'scripts/analysis/probe_m6_hinge_parallax_v5_1.py',
              ROOT/'scripts/tests/test_m6_hinge_parallax_v5_2.py'):
        pins[p.relative_to(ROOT).as_posix()] = sha256(p)
    return spec, plan, pins, run


def preflight(out):
    inherited = harness.preflight(out)
    reg, proof = out/'registration.json', out/'preflight.json'
    if not inherited:
        return False
    _, plan, _, run = sources()
    f, q = harness.read_frame(harness.REF/CASE, run['captures']['011_work'])
    stored = harness.v4.reference(f, run['captures']['011_work']['v3_marker'], q)
    m = run['captures']['014_work']
    f, q = harness.read_frame(harness.REF/CASE, m)
    rig = next(a for a in load(harness.RIG) if a['arm']=='ecm')
    d, clearance = optical.last_step(f, m['feedback'], stored, q, np.asarray(m['ecm']), rig, plan['camera'])
    passed = clearance >= 3.
    write(out/'clearance.json', dict(registration_sha256=sha256(reg), inherited_preflight_sha256=sha256(proof),
                                    frame_sha256=m['sha256'], delta_deg=d, predicted_extra_px=clearance,
                                    threshold_extra_px=3., passed=passed))
    print(f'final-step predicted extra clearance {clearance:.6f} px; live qualified: {passed}', flush=True)
    return passed


def live(args):
    out = args.out
    gate = load(out/'clearance.json')
    check(gate['passed'] and gate['registration_sha256']==sha256(out/'registration.json')
          and gate['inherited_preflight_sha256']==sha256(out/'preflight.json')
          and gate['predicted_extra_px']>=3., 'final-step screen did not qualify')
    return harness.live(args)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    harness.prior.base.add_arguments(p)
    p.set_defaults(host='127.0.0.1',port=24763)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--launch-simulator',type=Path)
    args = p.parse_args()
    with patch.multiple(harness, sources=sources, v5=optical):
        passed = live(args) if args.launch_simulator else preflight(args.out)
    raise SystemExit(0 if passed else 1)
