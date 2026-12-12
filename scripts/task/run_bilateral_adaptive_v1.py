"""Phase 2.6. Frozen Phase 2.5 grid with bounded pre-cut grip adaptation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import bilateral_adaptive_trial as adaptive
import run_bilateral_robustness_v1 as prior

live, ROOT, base, check = prior.live, prior.ROOT, prior.base, prior.check
SPEC = ROOT/'config/task/bilateral_adaptive_v1.json'
PARENT = ROOT/'validation/task/bilateral_robustness_v1/summary.json'


def manifest():
    baseline = base.load(PARENT)
    previous = prior.manifest()
    check(baseline['evidence_verified'] and len(baseline['cases']) == len(previous['screen']['cases']) == 12,
          'incomplete reference grid')
    pins = {path.name: base.sha256(path) for path in (SPEC, Path(__file__), Path(adaptive.__file__),
                                                    Path(adaptive.policy.__file__))}
    return dict(previous=previous, adaptation=base.load(SPEC), previous_summary=base.sha256(PARENT), pins=pins)


def prepare(args, name, batch):
    a = copy(args)
    a.out, a.challenge = args.out/name, name
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    r = live.registration(a, saved)
    check(r['hashes'] == batch['previous']['sources'], 'changed Phase 2.4 code or inputs')
    r['grip'], r['recovery'] = prior.settings(batch['previous']['screen'], name)
    r.update(batch_sha256=base.sha256(args.out/'registration.json'), slot=batch['previous']['screen']['cases'][name],
             outcome='pending', adaptation=batch['adaptation'], setup=dict(steps=[], probes=[], actions=[]))
    a.out.mkdir(exist_ok=False)
    base.write(a.out/'protocol.json', r)
    return a, plan, cfg, r


def simulate(a, plan, cfg, report):
    with TemporaryDirectory(dir=a.stage_dir, prefix='bilateral_') as temporary:
        a.stage_dir = Path(temporary)
        with live.grip.lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as instance:
            report['dedicated'] = instance
            client, sim = base.connect(a)
            try:
                w = live.cut.CutWorld(client, sim, a, cfg, mode='full')
                w.truth.strict = True
                report['controller_sha256'] = w.controller_sha256
                check(w.controller_sha256 == base.load(live.tension.PARENT)['controller_sha256'],
                      'different staged physics')
                try:
                    adaptive.run_trial(w, plan, report)
                except ValueError as exc:
                    # Mechanical refusals keep their complete partial evidence.
                    report.update(outcome='rejected', error=str(exc), traceback=traceback.format_exc())
                else:
                    check(report['phase'] == 'complete', 'incomplete trajectory')
                    report.update(outcome='completed', passed=True)
            finally:
                base.stop_simulation(client, sim)


def worker(port, jobs):
    results = {}
    for a, plan, cfg, r in jobs:
        a.port = port
        print('Starting', a.challenge, 'port', port, flush=True)
        try:
            simulate(a, plan, cfg, r)
        except Exception as exc:
            r.update(outcome='infrastructure_error', passed=False, error=str(exc), traceback=traceback.format_exc())
        finally:
            base.write(a.out/'result.json', r)
        results[a.challenge] = r['outcome']
        print('Finished', a.challenge, r['outcome'], r.get('error', ''), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24780)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ports = range(args.port, args.port+args.workers)
    check(args.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging path')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0, 20)), 'port occupied')
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    batch = manifest()
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    cases = batch['previous']['screen']['cases']
    jobs = [prepare(args, name, batch) for name in cases]
    # One process owns a simulator port pair, its client and a private staging directory.
    with ProcessPoolExecutor(args.workers) as pool:
        workers = [pool.submit(worker, port, jobs[i::args.workers]) for i, port in enumerate(ports)]
        outcomes = {k: v for f in workers for k, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == cases.keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete grid, inspect results')
    print('Collection finished. Run verify_bilateral_adaptive_v1.py for scoring.')


if __name__ == '__main__':
    main()
