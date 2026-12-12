"""Phase 2.7. Cross material, entry and slip factors with the frozen v3 policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import run_bilateral_adaptive_v3 as previous
from run_bilateral_adaptive_v3 import ROOT, base, check, first, live, paired

SPEC = ROOT/'config/task/bilateral_combined_v1.json'
PARENT = ROOT/'validation/task/bilateral_adaptive_v3/summary.json'
FACTORS = ('layer_mm', 'friction', 'depth_mm', 'offset_v_mm')


def make_cases(spec, reference):
    levels = spec['levels']
    check(set(levels) == set(FACTORS) and all(len(levels[k]) == len(set(levels[k])) == 2 for k in FACTORS),
          'every factor needs two distinct levels')
    check(set(levels['offset_v_mm']) == {-.4, .4} and spec['controls'] == ['nominal', 'drop_2', 'slip_plus',
          'slip_minus'], 'changed disturbance or controls')
    check(levels['layer_mm'] == [.5, .7] and levels['friction'] == [.4, .9]
          and levels['depth_mm'] == [2.5, 3.6], 'invalid screen levels')
    cases = {n: reference[n] for n in spec['controls']}
    for layer, friction, depth, slip in product(*(levels[k] for k in FACTORS)):
        label = f"t{layer*100:02.0f}_f{friction*100:02.0f}_d{depth*100:03.0f}"
        name = label+('_plus' if slip > 0 else '_minus')
        cases[name] = dict(fault='slip', layer_m=layer/1000, friction=friction, depth_mm=depth,
                           offset_v_mm=slip)
    check(len(cases) == 20, 'incomplete screen')
    return cases


def manifest():
    spec = base.load(SPEC)
    result = base.load(PARENT)
    check(base.sha256(PARENT) == spec['parent_summary_sha256'] and result['id'] == spec['parent']
          and result['evidence_verified'] and result['comparison']['target_met']
          and spec['setting'] == result['comparison']['selected'], 'unverified v3 result')
    parent = previous.manifest(spec['setting'])
    # Hash exactly the registration bytes written by base.write, including its final LF.
    digest = sha256((json.dumps(parent, indent=2, allow_nan=False)+'\n').encode()).hexdigest()
    check(digest == result['batch_sha256'], 'frozen trial or policy changed')
    cfg = previous.slot_batch(parent, 'nominal')
    screen = cfg['previous']['screen']
    cases = make_cases(spec, screen['cases'])
    return dict(study=spec, parent=parent, adaptation=cfg['adaptation'], cases=cases,
                spec_sha256=base.sha256(SPEC), runner_sha256=base.sha256(Path(__file__)))


def settings(batch, name):
    """All factors are fixture inputs. The same v3 policy runs in every slot."""
    case = batch['cases'][name]
    screen = batch['parent']['parent']['previous']['screen']
    if name in batch['study']['controls']:
        return first.prior.settings(screen, name)
    direction = 'slip_plus' if case['offset_v_mm'] > 0 else 'slip_minus'
    grip, recovery = first.prior.settings(screen, direction)
    grip.update(layer_m=case['layer_m'], friction=case['friction'])
    grip['arms']['psm1']['depth_mm'] = case['depth_mm']
    recovery['scenarios'] = {name: recovery['scenarios'][direction]}
    check(recovery['injection_after_step'] == 285
          and recovery['scenarios'][name]['offset_v_mm'] == case['offset_v_mm'], 'invalid disturbance')
    return grip, recovery


def prepare(args, name, batch):
    a = copy(args)
    a.out, a.challenge = args.out/name, name
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    report = live.registration(a, saved)
    check(report['hashes'] == batch['parent']['parent']['previous']['sources'], 'previous source drift')
    report['grip'], report['recovery'] = settings(batch, name)
    report.update(batch_sha256=base.sha256(args.out/'registration.json'), slot=batch['cases'][name],
                  outcome='pending', adaptation=batch['adaptation'], setup=dict(steps=[], probes=[], actions=[]))
    a.out.mkdir(exist_ok=False)
    base.write(a.out/'protocol.json', report)
    return a, plan, cfg, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24780, after_first=None)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ports = range(args.port, args.port+args.workers)
    check(args.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging path')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0, 20)), 'port occupied')
    batch = manifest()
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    jobs = [prepare(args, n, batch) for n in batch['cases']]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(paired.worker, port, jobs[i::args.workers]) for i, port in enumerate(ports)]
        outcomes = {n: v for f in futures for n, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == batch['cases'].keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete collection')
    print('Collection finished. Score with scripts/analysis/verify_bilateral_combined_v1.py.')


if __name__ == '__main__':
    main()
