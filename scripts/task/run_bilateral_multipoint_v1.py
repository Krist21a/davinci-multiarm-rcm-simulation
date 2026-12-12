"""Phase 2.8. Prospective replay of the Phase 2.7 grid with multipoint re-entry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np

import bilateral_multipoint_policy as policy
import run_bilateral_combined_v1 as combined
from run_bilateral_combined_v1 import ROOT, base, check, live, paired

cut, grip = live.cut, live.grip
SPEC = ROOT/'config/task/bilateral_multipoint_v1.json'
PARENT = ROOT/'validation/task/bilateral_combined_v1/summary.json'


def manifest():
    spec = base.load(SPEC)
    ref = base.load(PARENT)
    check(base.sha256(PARENT) == spec['summary_sha256'] and ref['evidence_verified']
          and ref['id'] == spec['parent'], 'unverified comparison')
    batch = combined.manifest()
    check(sha256((json.dumps(batch, indent=2, allow_nan=False)+'\n').encode()).hexdigest()
          == ref['batch_sha256'], 'old collection source drift')
    batch['extension'] = spec
    batch['extension_pins'] = {p.name:base.sha256(p) for p in (SPEC, Path(__file__), Path(policy.__file__))}
    first = ['nominal', 't50_f40_d360_plus', 't50_f40_d360_minus', 't50_f90_d250_minus']
    batch['order'] = first+[n for n in batch['cases'] if n not in first]
    return batch


class Trial(paired.CoordinatedTrial):
    def __init__(self, w, plan, report):
        super().__init__(w, plan, report)
        self.extension = base.load(SPEC)
        self.log28 = report['multipoint'] = dict(alarms=[], checks=[], aims=[])

    def observe(self):
        record = super().observe()
        if self.stage == 'active':
            for arm, h in record['health'].items():
                if h['state'] != 'stable':
                    signals = policy.flags(h, record['contacts'][arm], self.policy, self.spec['depth_min_mm'])
                    self.log28['alarms'].append(dict(frame=len(self.raw)-1, arm=arm,
                                                    primary=h['state'], signals=signals))
        return record

    def verify_deep(self, stage):
        ids = policy.deep_ids(self.raw[-1][0], self.r['monitor'][-1]['contacts']['psm1'],
                              self.w.u, self.w.v, self.spec['depth_min_mm'])
        self.log28['checks'].append(dict(stage=stage, frame=len(self.raw)-1, ids=ids))
        check(len(ids) >= self.extension['minimum_deep'], 'insufficient deep contacts at '+stage)

    def sample(self, name, holding, expected=None):
        edges = super().sample(name, holding, expected)
        if self.failed == 'psm1' and name in ('reclosed', 'recovered'):
            self.verify_deep(name)
        return edges

    def guard(self, entry):
        super().guard(entry)
        if self.failed != 'psm1':
            return
        k = len(self.raw)-1
        event = self.r['events'][-1]
        if self.stage == 'withdraw' and k == event['start']+16:
            check(not entry['contacts']['psm1'] and 'plan' not in self.log28, 'replan requires open jaw')
            rec = policy.candidates(self.raw[k][0], self.w.u, self.w.v, self.grip, self.extension,
                                    self.spec['depth_min_mm'], self.w.args.out/'psm1_closed.npz')
            self.log28['plan'] = rec
            # Keep the initial validated grip intact. The inherited re-entry
            # and subsequent feedback use this one new edge-relative command.
            self.grip = deepcopy(self.grip)
            self.grip['arms']['psm1']['depth_mm'] = rec['selected_mm']
            self.r['regrasp_grip'] = self.grip
            print('Re-entry', self.r['scenario'], rec, flush=True)
        if self.stage == 'reload' and k == event['reclosed']+1:
            self.verify_deep('first_reload')

    def aim(self, target):
        w = self.w
        with w.truth.purpose('mechanical_cut_planning'):
            nodes = w.nodes()
        return nodes, cut.aim(nodes, target, w.args.model, w.u, w.v, self.spec['aim_before_diagonal_mm'])

    def cut(self):
        w, port = self.w, self.port
        for k, target in enumerate(self.spec['targets']):
            self.phase('align_'+str(target))
            nodes, (point, z, x) = self.aim(target)
            if k == 0:
                entry = self.solve(nodes[0, 11:13].mean(0)-self.spec['entry_before_edge_mm']*.001*w.v, z, x)
                self.move(entry)
            limit = self.spec['max_advance_mm'][k]
            start = self.solve(point-.001*limit*w.v, z, x)
            self.move(start)
            _, (before, _, _) = self.aim(target)
            end = self.solve(point, z, x)
            self.scissors(True)
            _, (after, _, _) = self.aim(target)
            aimed, rec = policy.endpoint(point, before, after, w.v, limit)
            rec.update(row=target, opening_frame=len(self.raw)-1)
            self.log28['aims'].append(rec)
            if rec['refreshed']:
                end = self.solve(aimed, z, x)
                print('Refresh', self.r['scenario'], target, rec['forecast_mm'], flush=True)
            self.phase('advance_'+str(target))
            self.move(end, closed=False)
            cut.overview(w, f'{2*k+2:02d}_before_{target}')
            fresh, (actual, _, _) = self.aim(target)
            tip = grip.matrix(w, w.cutter+'_tcp')[:, 3]
            rec.update(closure_frame=len(self.raw)-1, tip_m=tip.tolist(),
                       original_drift_mm=float(np.linalg.norm(actual-point)*1000),
                       residual_mm=float(np.linalg.norm(actual-aimed)*1000),
                       tip_error_mm=float(np.linalg.norm(actual-tip)*1000))
            check(np.linalg.norm(actual-aimed) < policy.LIMIT_M, 'stale target at closure')
            check(np.linalg.norm(actual-tip) < policy.LIMIT_M, 'measured tip outside target bound')
            self.r['room_mm'].append(cut.check_sweep(w, fresh, target, aimed))
            self.phase('cut_'+str(target))
            self.scissors(False)
            edges = self.sample('cut_'+str(target), True, target)
            base.write(w.args.out/f'edges_{target}.json', edges)
            self.phase('review_'+str(target))
            self.move(start)
            self.move(entry)
            cut.overview(w, f'{2*k+3:02d}_after_{target}')
        self.phase('return_ready')
        self.move(port.ready_q)
        check(port.ready() and port.closures == 4, 'return to ready failed')
        self.final = self.sample('ready', True, self.spec['goal_rows'])
        self.r['continuous_ids'] = {a: sorted(ids) for a, ids in self.common.items()}
        cut.overview(w, '10_ready')
        grip.capture(w, w.args.out, 'after_cut')
        w.on_step = None


def run_trial(w, plan, report):
    trial = Trial(w, plan, report)
    try:
        trial.load()
        report['inward'] = w.u.tolist()
        report['origins'] = {a: trial.target(a, 0.).tolist() for a in cut.SIDES}
        trial.cut()
        check(len(report['decisions']) == 20, 'missing feedback windows')
        trial.release()
        challenge = trial.policy['scenarios'][report['scenario']]
        events = report['events']
        check(len(events) == int(bool(challenge)), 'incorrect intervention count')
        if challenge:
            event = events[0]
            alarms = report['multipoint']['alarms']
            check(len(alarms) == 1 and alarms[0]['arm'] == challenge['arm']
                  and alarms[0]['signals'][challenge['expected']], 'missed expected signal')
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


def worker(port, jobs):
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
    jobs = [combined.prepare(args, n, batch) for n in batch['order']]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(worker, port, jobs[i::args.workers]) for i, port in enumerate(ports)]
        outcomes = {n: v for f in futures for n, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == batch['cases'].keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete collection')
    print('Collection finished. Score with scripts/analysis/verify_bilateral_multipoint_v1.py.')


if __name__ == '__main__':
    main()
