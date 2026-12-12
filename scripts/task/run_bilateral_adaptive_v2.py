"""Phase 2.6 second screen. Preserve support when correcting an asymmetric probe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np

import run_bilateral_adaptive_v1 as first
from run_bilateral_adaptive_v1 import ROOT, adaptive, base, check, live

SPEC = ROOT/'config/task/bilateral_adaptive_v2.json'


def manifest():
    batch = first.manifest()
    batch['adaptation']['coordination'] = base.load(SPEC)
    for path in (SPEC, Path(__file__)):
        batch['pins'][path.name] = base.sha256(path)
    return batch


def supporting_angle(config, previous, moved_mm):
    """Keep the adjacent jaw loaded. Only increase compression for marginal transfer."""
    limits = config['coordination']
    if not np.isfinite((previous, moved_mm)).all() or previous < config['minimum_angle_rad']:
        raise ValueError('invalid supporting arm measurement')
    if moved_mm >= round(limits['margin_fraction']*config['probe_mm'], 12):
        return previous
    return round(max(config['minimum_angle_rad'], previous-limits['support_tighten_rad']), 9)


class CoordinatedTrial(adaptive.AdaptiveTrial):
    def aperture_one(self, arm, rad):
        # This hook runs after the two unloaded frames and before the first
        # opening command of the sole pre-cut retry. Never fire during a cut.
        if (self.w.on_step == self.record_transition and self.adjust_stage == 'open'
                and self.log['actions'][-1]['kind'] == 'probe' and rad == self.grip['open_rad']):
            other = next(a for a in adaptive.SIDES if a != arm)
            observation = self.log['probes'][-1]
            check(observation['deficient'] == arm and 'support' not in self.log, 'unexpected retry')
            p = self.grip['arms'][other]
            previous = p['close_rad']
            target = supporting_angle(self.adapt, previous, observation['moved_mm'][other])
            self.log['support'] = dict(arm=other, previous=previous, target=target, step=len(self.extra))
            if target != previous:
                self.interlock()
                super().aperture_one(other, target)
                p['close_rad'] = target
                print('Support', self.r['scenario'], self.log['support'], flush=True)
        super().aperture_one(arm, rad)


def run_trial(w, plan, report):
    trial = CoordinatedTrial(w, plan, report)
    try:
        trial.load()
        report['inward'] = w.u.tolist()
        report['origins'] = {a: trial.target(a, 0.).tolist() for a in adaptive.SIDES}
        trial.cut()
        check(len(report['decisions']) == 20, 'missing feedback windows')
        trial.release()
        challenge = trial.policy['scenarios'][report['scenario']]
        events = report['events']
        check(len(events) == int(bool(challenge)), 'incorrect intervention count')
        if challenge:
            event = events[0]
            check(event['arm'] == challenge['arm'] and event['alarm']['state'] == challenge['expected']
                  and event['resumed'], 'incorrect alarm or incomplete recovery')
    finally:
        w.hold()
        if trial.extra:
            nodes, tcp = zip(*trial.extra)
            np.savez_compressed(w.args.out/'setup.npz', nodes=nodes, tcp=tcp, u=w.u, v=w.v)
            report['setup_sha256'] = base.sha256(w.args.out/'setup.npz')
        if trial.raw:
            nodes, tcp = zip(*trial.raw)
            np.savez_compressed(w.args.out/'support.npz', nodes=nodes, tcp=tcp, u=w.u, v=w.v)
            report['support_sha256'] = base.sha256(w.args.out/'support.npz')
        if trial.frames:
            np.savez_compressed(w.args.out/'centre.npz', centre=np.asarray(trial.frames), rest=w.cutline_rest_m)
            report['centre_sha256'] = base.sha256(w.args.out/'centre.npz')
        if w.sheet_origin is not None:
            with w.truth.purpose('scoring'):
                base.write(w.args.out/'final.json', w.call('tissueConstraints'))
                report['tissue'] = w.truth.tissue_stats()
            report.update(truth=w.truth.reads_by_purpose, rcm=w.call('getRCMStats'))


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
                    run_trial(w, plan, report)
                except ValueError as exc:
                    # Mechanical refusals keep their complete partial evidence.
                    report.update(outcome='rejected', error=str(exc), traceback=traceback.format_exc())
                else:
                    check(report['phase'] == 'complete', 'incomplete trajectory')
                    report.update(outcome='completed', passed=True)
            finally:
                base.stop_simulation(client, sim)


def wait_for_predecessors(port, jobs):
    """Only reuse a paired lane after the corresponding first-screen processes exited."""
    previous = jobs[0][0].after_first
    if previous is None:
        return
    deadline = time.monotonic()+3600
    for a, _, _, _ in jobs:
        path = previous/a.challenge/'result.json'
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError('first screen still pending on port '+str(port))
            try:
                data = base.load(path)
            except (FileNotFoundError, ValueError):
                time.sleep(2.)
                continue
            lane = data['dedicated']
            check(lane['ports'] == [port, port+20] and lane['exited'] and lane['ports_free']
                  and data['outcome'] in ('completed', 'rejected'), 'unverified prior lane')
            break


def worker(port, jobs):
    wait_for_predecessors(port, jobs)
    results = {}
    for a, plan, cfg, r in jobs:
        a.port = port
        print('Starting', a.challenge, 'port', port, flush=True)
        try:
            simulate(a, plan, cfg, r)
        except Exception as exc:
            r.update(outcome='infrastructure_error', passed=False, error=str(exc), traceback=traceback.format_exc())
            raise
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
    parser.add_argument('--after-first', type=Path, help='wait per port for a matching v1 batch with the same worker count')
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ports = range(args.port, args.port+args.workers)
    check(args.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging path')
    if args.after_first is None:
        check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0, 20)), 'port occupied')
    else:
        check(base.load(args.after_first/'registration.json') == first.manifest(), 'unmatched first screen')
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    batch = manifest()
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    cases = batch['previous']['screen']['cases']
    jobs = [first.prepare(args, name, batch) for name in cases]
    # One process owns a simulator port pair, its client and a private staging directory.
    with ProcessPoolExecutor(args.workers) as pool:
        workers = [pool.submit(worker, port, jobs[i::args.workers]) for i, port in enumerate(ports)]
        outcomes = {k: v for f in workers for k, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == cases.keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete grid, inspect results')
    print('Collection finished. Run verify_bilateral_adaptive_v1.py with both screens for scoring.')


if __name__ == '__main__':
    main()
