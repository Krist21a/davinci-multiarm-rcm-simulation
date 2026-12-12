"""Smaller coordinated closure increments. Run the diagnostic pilot or a fresh full grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import run_bilateral_adaptive_v2 as paired
from run_bilateral_adaptive_v2 import ROOT, base, check, first, live

SPEC = ROOT/'config/task/bilateral_adaptive_v3.json'


def manifest(setting=None):
    study = base.load(SPEC)
    previous = paired.manifest()
    check(setting is None or setting in study['treatments'], 'unknown setting')
    inputs = previous['previous']['screen']['cases']
    if setting:
        slots = {n: dict(source=n, setting=setting) for n in inputs}
    else:
        slots = {'nominal': dict(source='nominal', setting=None)}
        slots.update({n: dict(source=study['source_case'], setting=n) for n in study['treatments']})
    pins = {p.name: base.sha256(p) for p in (SPEC, Path(__file__))}
    return dict(parent=previous, study=study, setting=setting, slots=slots, pins=pins)


def slot_batch(registration, name):
    """The trial receives one static policy, never a case-dependent decision rule."""
    slot = registration['slots'][name]
    cfg = deepcopy(registration['parent'])
    inputs = cfg['previous']['screen']['cases']
    inputs[name] = inputs[slot['source']]
    if slot['setting']:
        angles = registration['study']['treatments'][slot['setting']]
        limits = cfg['adaptation']
        check(0 < angles['tighten_rad'] <= limits['tighten_rad']
              and 0 < angles['support_tighten_rad'] <= limits['coordination']['support_tighten_rad'],
              'correction outside parent envelope')
        limits['tighten_rad'] = angles['tighten_rad']
        limits['coordination']['support_tighten_rad'] = angles['support_tighten_rad']
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24780, after_first=None)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--setting', choices=list(base.load(SPEC)['treatments']),
                        help='run the full grid with this pilot setting, omit to run the pilot')
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ports = range(args.port, args.port+args.workers)
    check(args.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging path')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0, 20)), 'port occupied')
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    reg = manifest(args.setting)
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', reg)
    jobs = [first.prepare(args, n, slot_batch(reg, n)) for n in reg['slots']]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(paired.worker, port, jobs[i::args.workers]) for i, port in enumerate(ports)]
        outcomes = {n: v for f in futures for n, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == reg['slots'].keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete grid, inspect results')
    print('Collection finished. Run verify_bilateral_adaptive_v3.py to evaluate.')


if __name__ == '__main__':
    main()
