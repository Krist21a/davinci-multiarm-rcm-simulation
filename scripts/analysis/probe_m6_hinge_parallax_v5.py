"""Once-only persistent-occlusion probe using sensor-edge rather than ROI-edge truncation."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import probe_m6_hinge_parallax_v4 as prior
import m6_hinge_parallax as v4
import m6_hinge_parallax_v5 as v5

ROOT = prior.ROOT
SPEC = ROOT/'config/task/m6_hinge_parallax_probe_v5.json'
REF = ROOT/'validation/task/m6_hinge_parallax_probe_v4_r2'
CASE = 'occlusion_persistent'
RIG = ROOT/'config/instruments/rcm_config.json'
check, load, sha256, verify, write = prior.check, prior.load, prior.sha256, prior.verify, prior.write


def sources():
    spec = load(SPEC)
    old, plan = prior._load_and_verify_spec()
    spec['probe_criteria'] = old['probe_criteria']
    for rel, digest in spec['predecessors'].items():
        verify(ROOT/rel, digest)
    reg = load(REF/'registration.json')
    for rel, digest in reg['sources'].items():
        verify(ROOT/rel, digest)
    d = load(REF/'decision.json')
    run = load(verify(REF/CASE/'run.json', d['cases'][CASE]['run_sha256']))
    check(d['registration_sha256'] == sha256(REF/'registration.json')
          and run['registration_sha256'] == d['registration_sha256']
          and not d['cases'][CASE]['passed'], 'unbound v4 obstacle trajectory')
    paths = [Path(__file__).resolve(), SPEC, RIG, Path(v5.__file__),
             ROOT/'scripts/tests/test_m6_hinge_parallax_v5.py']
    paths.extend(verify(REF/CASE/m['file'], m['sha256'])
                 for name, m in run['captures'].items() if name in {f'{i:03d}_work' for i in range(11,15)})
    pins = dict(reg['sources'], **spec['predecessors'])
    pins.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})
    plan.update(id=spec['id'], order=spec['order'], probe=spec)
    return spec, plan, pins, run


def read_frame(folder, m):
    with np.load(verify(folder/m['file'], m['sha256'])) as a:
        f = SimpleNamespace(rgb=a['rgb'], depth=a['depth'], R=a['cam_R'], t=a['cam_t'],
                            far=float(a['far']), focal=float(a['focal']))
        return f, a['q']


def preflight(out):
    spec, plan, pins, run = sources()
    out.mkdir(exist_ok=False)
    reg = out/'registration.json'
    write(reg, dict(plan=plan, probe_spec=spec, sources=pins))
    cfg = plan['camera']
    rig = next(k for k in load(RIG) if k['arm']=='ecm')
    frames = run['captures']
    first = frames['011_work']
    f, q = read_frame(REF/CASE, first)
    stored = v4.reference(f, first['v3_marker'], q)
    check(stored is not None, 'missing closed pre-injection marker reference')
    rows = []
    for old in run['probe']['steps']:
        tick = old['tick']
        m = frames[f'{tick:03d}_work']
        f, q = read_frame(REF/CASE, m)
        ecm = np.asarray(m['ecm'])
        args = f, m['feedback'], stored, q, ecm, rig, cfg, old['remaining']
        candidate, refusal = None, None
        try:
            candidate = v5.proposal(*args)
        except ValueError as exc:
            refusal = str(exc)
        bounded = bool(candidate is not None and 0 < np.linalg.norm(candidate[1]) <= cfg['max_step_deg']+1e-8
                       and np.all(abs(ecm[:2]+candidate[1]) <= [rig['limits'][k]+1e-8 for k in ('yaw_deg','pitch_deg')]))
        if tick < 14:
            passed = bounded and np.allclose(candidate, (old['proposal_total_deg'], old['proposal_step_deg']),
                                            atol=1e-8, rtol=0)
        else:
            try:
                v4.proposal(*args)
            except ValueError as exc:
                original = str(exc)
            else:
                original = None
            passed = bounded and original == old['proposal_error'] == 'truncated near contour at protected ray'
        rows.append(dict(tick=tick, passed=passed, remaining=old['remaining'], refusal=refusal, proposal=candidate))
    passed = [r['tick'] for r in rows] == [12,13,14] and all(r['passed'] for r in rows)
    write(out/'preflight.json', dict(registration_sha256=sha256(reg), passed=passed, rows=rows))
    print('v5 archived-frame preflight:', passed, flush=True)
    return passed


class Port(prior.ProbePort):
    """Reproduce the two initial v4 commands before the new planner can act at tick 14."""
    recorded = ()

    def ecm(self, target):
        index = self.corrections-1
        if index < len(self.recorded):
            current = np.asarray(self.w.target_of(self.w.view))
            old = self.recorded[index]
            check(np.allclose(current, old['ecm'], atol=1e-8, rtol=0)
                  and np.allclose(target, current+np.r_[old['proposal_step_deg'],0.], atol=1e-8, rtol=0),
                  'v4 prefix ECM command differs')
        check(self.stationary() and self.closures == 2, 'ECM outside closed two-bite probe')
        return super().ecm(target)


def live(args):
    spec, plan, pins, archived = sources()
    folder = args.out
    cfg = load(folder/'registration.json')
    proof = load(folder/'preflight.json')
    check(cfg == dict(plan=plan, probe_spec=spec, sources=pins) and proof['passed']
          and proof['registration_sha256'] == sha256(folder/'registration.json')
          and not (folder/'live').exists(), 'unqualified or no longer fresh probe')
    Port.recorded = archived['probe']['steps'][:2]
    args.out = folder/'live'
    # Keep the v4 runner and its scoring implementation byte-identical and scoped.
    with patch.multiple(prior, _load_and_verify_spec=lambda:(spec,plan), optical=v5, ProbePort=Port):
        result = prior.run_probe(args)
    run = load(verify(args.out/CASE/'run.json', result['cases'][CASE]['run_sha256']))
    steps = (run.get('probe') or {}).get('steps', [])
    paired = [r for r in steps if r['tick'] in (12,13,14)]
    gates = dict(inherited_probe=result['passed'], two_setup_closures=run.get('closures')==2,
                 fixed_insertion=bool(steps) and all(s['ecm'][2]==.08 for s in steps),
                 historical_prefix=[s['tick'] for s in paired]==[12,13,14]
                 and all(run['captures'][s['file'][:-4]]['sha256'] ==
                         archived['captures'][s['file'][:-4]]['sha256'] for s in paired))
    result = dict(protocol=spec['id'], registration_sha256=sha256(folder/'registration.json'),
                  preflight_sha256=sha256(folder/'preflight.json'), inherited_decision_sha256=sha256(args.out/'decision.json'),
                  gates=gates, passed=all(gates.values()), cases=result['cases'])
    write(folder/'decision.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    prior.base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24763)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--launch-simulator', type=Path, help='only after a passing preflight in --out')
    args = parser.parse_args()
    raise SystemExit(0 if (live(args) if args.launch_simulator else preflight(args.out)) else 1)
