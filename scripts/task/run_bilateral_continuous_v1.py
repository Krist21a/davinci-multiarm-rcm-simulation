"""Phase 2.9. Continuous deep support from reclosure through closed ready."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np

import bilateral_continuous_policy as policy
import run_bilateral_multipoint_v1 as previous
from run_bilateral_multipoint_v1 import ROOT, base, check, cut, live

SPEC = ROOT/'config/task/bilateral_continuous_v1.json'
PARENT = ROOT/'validation/task/bilateral_multipoint_v1/summary.json'


def digest(batch):
    return sha256((json.dumps(batch, indent=2, allow_nan=False)+'\n').encode()).hexdigest()


def select(rows, choices):
    check(len(rows) == len(choices) and {r['name'] for r in rows} == set(choices), 'incomplete pilot')
    eligible = []
    for r in rows:
        if r['name'] == 'nominal':
            check(r['replicated'] and r['completed'], 'control not reproduced')
        elif r['continuous_pass']:
            margin = r['psm3_second_margin_mm']
            check(r['released'] and r['signal_hit'] and np.isfinite(margin) and margin > 0,
                  'unsupported pilot candidate')
            offset = choices[r['name']]
            eligible.append((margin, -abs(offset), offset))
    return max(eligible)[2] if eligible else None


def manifest(pilot=None):
    spec, reference = base.load(SPEC), base.load(PARENT)
    check(base.sha256(PARENT) == spec['parent_summary_sha256'] and reference['id'] == spec['parent']
          and reference['evidence_verified'] and reference['comparison']['full_target_met'], 'parent mismatch')
    parent = previous.manifest()
    check(digest(parent) == reference['batch_sha256'], 'different parent registration')
    sources = {p.name:base.sha256(p) for p in (SPEC, Path(__file__), Path(policy.__file__))}
    slots = parent['cases']
    common = dict(study=spec, prior=parent, pins=sources)
    if pilot is None:
        choices = {'nominal':0.}
        choices.update({f'offset_{i}':x for i, x in enumerate(spec['offsets_mm'])})
        cases = {n:slots['nominal' if n == 'nominal' else spec['pilot_source']] for n in choices}
        return dict(**common, stage='pilot', cases=cases, offsets=choices)
    evidence = base.load(pilot)
    registration = manifest()
    check(evidence['id'] == spec['id'] and evidence['stage'] == 'pilot' and evidence['evidence_verified']
          and evidence['batch_sha256'] == digest(registration) and evidence['control_match']
          and evidence['selected_mm'] in spec['offsets_mm']
          and select(evidence['cases'], registration['offsets']) == evidence['selected_mm'],
          'no verified selection')
    cases = slots.copy()
    for group in spec['holdouts']:
        for sign, suffix in ((1,'plus'), (-1,'minus')):
            cases[group['name']+'_'+suffix] = dict(fault='slip', layer_m=group['layer_mm']*.001,
                friction=group['friction'], depth_mm=group['depth_mm'], offset_v_mm=sign*group['slip_mm'])
    check(len(cases) == 24, 'wrong number of slots')
    return dict(**common, stage='comparison', pilot_sha256=base.sha256(pilot), cases=cases,
                offsets=dict.fromkeys(cases, evidence['selected_mm']))


def settings(batch, name):
    slot = batch['cases'][name]
    screen = batch['prior']['parent']['parent']['previous']['screen']
    if name in batch['prior']['study']['controls']:
        grip, recovery = previous.combined.first.prior.settings(screen, name)
    else:
        grip, recovery = base.load(live.grip.SPEC), base.load(live.SPEC)
        grip.update(layer_m=slot['layer_m'], friction=slot['friction'])
        grip['arms']['psm1']['depth_mm'] = slot['depth_mm']
        fault = recovery['scenarios']['slip']
        fault['offset_v_mm'] = slot['offset_v_mm']
        recovery['scenarios'] = {name:fault}
    arm = grip['arms']['psm3']
    arm['shift_mm'] = policy.shift(arm['shift_mm'], grip['layer_m'], batch['offsets'][name])
    return grip, recovery


def prepare(args, name, batch):
    a = copy(args)
    a.out, a.challenge = args.out/name, name
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    report = live.registration(a, saved)
    check(report['hashes'] == batch['prior']['parent']['parent']['previous']['sources'], 'previous source drift')
    report['grip'], report['recovery'] = settings(batch, name)
    report.update(batch_sha256=base.sha256(args.out/'registration.json'), slot=batch['cases'][name],
                  outcome='pending', adaptation=batch['prior']['adaptation'],
                  setup=dict(steps=[], probes=[], actions=[]), support_step_mm=batch['study']['limited_step_mm'])
    a.out.mkdir(exist_ok=False)
    base.write(a.out/'protocol.json', report)
    return a, plan, cfg, report


class Trial(previous.Trial):
    def guard(self, entry):
        # The parent constructs its projection and clones the grip at the end
        # of withdrawal. This is still before any re-entry command.
        super().guard(entry)
        if (self.failed == 'psm1' and self.stage == 'withdraw'
                and len(self.raw)-1 == self.r['events'][-1]['start']+16):
            plan = self.log28['plan']
            plan['previous_mm'] = plan['selected_mm']
            plan['selected_mm'] = policy.prefer_centre(plan)
            self.grip['arms']['psm1']['depth_mm'] = plan['selected_mm']
            print('Final re-entry', self.r['scenario'], plan['selected_mm'], flush=True)

    def update(self, frame):
        cfg = self.cfg
        support = policy.supports(self.raw[-1][0], self.r['monitor'][-1]['contacts'], self.w.u, self.w.v,
                                  self.grip['layer_m'])
        resumed = bool(self.r['events'] and self.r['events'][-1]['resumed'])
        request = live.tension.policy.decision(cfg, 'feedback', self.pull, frame['strain'])['request_mm']
        limit = policy.step_limit(cfg['max_step_mm'], self.r['support_step_mm'], resumed, support, request)
        # Preserve both IK preflights, pose readbacks, parking and rate guards.
        self.cfg = dict(cfg, max_step_mm=limit)
        try:
            super().update(frame)
        finally:
            self.cfg = cfg
        self.r['decisions'][-1].update(deep=support, step_limit_mm=limit)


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
    parser.add_argument('--pilot', type=Path, help='Verified pilot summary for a fresh comparison')
    args = parser.parse_args()
    ports = range(args.port, args.port+args.workers)
    check(args.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging path')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0, 20)), 'port occupied')
    batch = manifest(args.pilot)
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    jobs = [prepare(args, n, batch) for n in batch['cases']]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(worker, port, jobs[i::args.workers]) for i, port in enumerate(ports)]
        outcomes = {n: v for f in futures for n, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == batch['cases'].keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete collection')
    print('Collection finished. Score with scripts/analysis/verify_bilateral_continuous_v1.py.')


if __name__ == '__main__':
    main()
