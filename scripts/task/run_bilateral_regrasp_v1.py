"""Phase 2.4. Guarded single-arm regrasp during a closed-cutter review."""
import argparse
from pathlib import Path

import numpy as np

import bilateral_grip_monitor as monitor
import run_bilateral_tension_v1 as tension

ROOT, base, grip, cut, check = tension.ROOT, tension.base, tension.grip, tension.cut, tension.check
SPEC = ROOT/'config/task/bilateral_regrasp_v1.json'
PARENT = ROOT/'validation/task/bilateral_tension_v1/score.json'
STOP = dict(arm='psm3', open_rad=.075, after_step=161, cutter_rad=.5,
            expected='lost', action='hold on first sample, no blade closure or regrasp, no edge loss')


class RegraspTrial(tension.TensionTrial):
    def __init__(self, w, plan, report):
        super().__init__(w, plan, report)
        self.policy = report['recovery']
        check(self.required == self.policy['minimum_nodes'], 'support configuration mismatch')
        self.refs = {}
        self.raw = []
        self.paused = False
        self.stage = 'active'
        self.failed = None

    def move(self, q, closed=True):
        check(not self.paused, 'motion locked')
        super().move(q, closed)
        if self.r['scenario'] != 'open_drop' and len(self.r['tracking']) == self.policy['injection_after_step']:
            fault = self.policy['scenarios'][self.r['scenario']]
            if fault:
                self.parked()
                self.inject(fault)

    def scissors(self, opening):
        check(not self.paused, 'blade locked')
        super().scissors(opening)
        if opening and self.r['scenario'] == 'open_drop' and not self.port.closures:
            check(len(self.r['tracking']) == STOP['after_step'], 'incorrect stop challenge timing')
            self.inject(STOP)
            raise ValueError('missed open-cutter alarm')

    def observe(self):
        w = self.w
        with w.truth.purpose('contact_monitor'):
            nodes = w.nodes()
        contacts = self.contacts()
        tcp = {a: grip.matrix(w, a+'_tcp') for a in cut.SIDES}
        if not self.refs:
            self.refs = {a: monitor.reference(cs) for a, cs in self.r['checkpoints']['closed']['contacts'].items()}
        health = {}
        for a, sign in cut.SIDES.items():
            health[a] = monitor.measure(nodes, tcp[a], contacts[a], self.refs[a], self.common[a],
                                        sign*w.u, w.v, 0 if sign == 1 else -1, self.grip['layer_m'],
                                        self.required, self.spec['depth_min_mm'], self.policy['slip_mm'])
        self.raw.append((nodes.copy(), np.stack(list(tcp.values()))))
        entry = dict(stage=self.stage, time_s=w.sim.getSimulationTime(), contacts=contacts, health=health,
                     step_before=len(self.r['tracking']), closures=self.port.closures)
        self.r['monitor'].append(entry)
        return entry

    def track(self):
        entry = self.observe()
        if all(h['state'] == 'stable' for h in entry['health'].values()):
            super().track()
            return
        # The ordinary step observer owns the interlock, even during fault injection.
        self.paused = True
        entry.update(stage='alarm', blade_rad=self.port.grip().tolist(), cutter_q=self.port.q().tolist())
        parked = (self.r['phase'].startswith('review_') and 15 <= self.tick <= 30 and self.port.closed()
                  and np.allclose(entry['cutter_q'], self.entry, rtol=0, atol=1e-6))
        arm = monitor.intervention(entry['health'], parked, len(self.r['events']) < self.policy['attempts'])
        self.start_pause()
        self.recover(arm)
        if self.tick < 30:
            # An interrupted review tick is retried only after requalification.
            self.w.steps(1)

    def start_pause(self):
        self.cut_table = self.w.call('tissueConstraints')
        expected = self.spec['targets'][self.port.closures-1]
        check(np.array_equal(self.cut_table, base.load(self.w.args.out/f'edges_{expected}.json')),
              'edge table changed since closure')
        self.anchor = np.stack([self.target(a, self.pull) for a in cut.SIDES])
        self.orientation = self.raw[-2][1][:, :, :3].copy()
        self.before = self.r['tracking'][-1]['strain']
        self.w.on_step = self.pause_tick

    def aperture_one(self, arm, rad):
        w = self.w
        check(w.call('setGrip', w.index[arm], rad) is True, arm+' aperture refused')
        check(all(abs(w.sim.getJointPosition(w.by[n])-rad) < 1e-6 for n in w.arm_cfg[arm]['grip_joints']),
              'aperture mismatch')

    def inject(self, fault):
        """Disturb the mechanism once. No writes to the detector or PBD state."""
        arm = fault['arm']
        if 'open_rad' in fault:
            self.aperture_one(arm, fault['open_rad'])
        else:
            point = self.target(arm, self.pull)+.001*fault['offset_v_mm']*self.w.v
            grip.pose(self.w, arm, point, self.axis[arm], self.normal)
        self.w.steps(1)
        check(self.r['events'] and self.r['events'][-1]['resumed'], 'unobserved challenge')

    def pause_tick(self):
        self.guard(self.observe())

    def guard(self, entry):
        w, p = self.w, self.port
        check(self.paused and self.r['phase'].startswith('review_') and 1 <= p.closures <= 4,
              'pause outside review')
        with w.truth.purpose('safety_monitor'):
            stats = w.truth.tissue_stats()
            edges = w.call('tissueConstraints')
        with w.truth.purpose('tension_until_m6'):
            strain = w.cut_line_tension()
        entry.update(strain=strain, cutter_q=p.q().tolist(), closed=p.closed(),
                     rcm=w.call('getRCMStats'), unchanged=np.array_equal(edges, self.cut_table),
                     torn=stats['torn'], blade_events=len(stats['cut_events']))
        entry['jaw_rad'] = {a: [w.sim.getJointPosition(w.by[n]) for n in w.arm_cfg[a]['grip_joints']]
                            for a in cut.SIDES}
        check(entry['closed'] and np.allclose(entry['cutter_q'], self.entry, rtol=0, atol=1e-6),
              'cutter moved or opened during hold')
        check(entry['unchanged'] and stats['torn'] == 0 and entry['blade_events'] == p.closures,
              'damage while paused')
        check(all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005
                  for s in entry['rcm']), 'motion fault during recovery')
        check(.02 <= strain <= .25, 'strain excursion during recovery')
        for j, a in enumerate(cut.SIDES):
            if a != self.failed:
                m = self.raw[-1][1][j]
                check(np.linalg.norm(m[:, 3]-self.anchor[j]) < 1e-5
                      and np.allclose(m[:, :3], self.orientation[j], atol=1e-6, rtol=0),
                      'supporting tool moved')
            elif self.stage not in ('reload', 'settle'):
                if self.stage in ('open', 'withdraw', 'locate', 'enter'):
                    check(not entry['contacts'][a], 'unexpected compression in open jaw')
                continue
            h = entry['health'][a]
            check(h['state'] == 'stable', f'{a} unstable during {self.stage}: {h}')
            self.common[a].intersection_update(h['retained'])

    def translate(self, target, count):
        w, a = self.w, self.failed
        start = grip.matrix(w, a+'_tcp')[:, 3]
        for point in np.linspace(start, target, count+1)[1:]:
            grip.pose(w, a, point, self.axis[a], self.normal)
            check(np.linalg.norm(grip.matrix(w, a+'_tcp')[:, 3]-point) < 1e-5, 'pose readback')
            w.steps(2)

    def recover(self, arm):
        w, p = self.w, self.port
        self.failed = arm
        event = dict(arm=arm, start=len(self.raw)-1, pull_mm=self.pull, strain_before=self.before,
                     previous_ids=sorted(self.common[arm]), resumed=False)
        self.r['events'].append(event)
        alarm = self.r['monitor'][-1]
        event['alarm'] = alarm['health'][arm]
        print('pause', arm, event['alarm'], flush=True)
        self.guard(alarm)
        grip.capture(w, w.args.out, 'alarm')
        self.stage = 'open'
        self.aperture_one(arm, self.grip['open_rad'])
        w.steps(2)
        self.stage = 'withdraw'
        inward = w.u*cut.SIDES[arm]
        outside = self.grip['approach_mm']*.001*inward
        self.translate(self.edge[arm]+outside, 4)
        w.steps(6)
        grip.capture(w, w.args.out, 'withdrawn')
        self.stage = 'locate'
        cfg = self.grip['arms'][arm]
        edge = self.raw[-1][0][6:8, 0 if cut.SIDES[arm] == 1 else -1].mean(0)
        self.edge[arm] = edge+.001*(cfg['shift_mm']*w.v-.05*self.normal)
        event['origin'] = self.target(arm, 0.).tolist()
        self.translate(self.edge[arm]+outside, 1)
        self.stage = 'enter'
        self.translate(self.target(arm, 0.), 4)
        self.stage = 'close'
        for rad in (.035, .020, .016, cfg['close_rad']):
            self.aperture_one(arm, rad)
            w.steps(2)
        rows = self.spec['targets'][p.closures-1]
        self.sample('reclosed', True, rows)
        cs = self.r['checkpoints']['reclosed']['contacts'][arm]
        check(len(cs) >= self.required, 'insufficient new support')
        self.refs[arm] = monitor.reference(cs)
        self.common[arm] = set(self.refs[arm])
        event.update(reclosed=len(self.raw)-1, new_ids=sorted(self.common[arm]))
        before = self.raw[-1][0].reshape(-1, 3)
        self.stage = 'reload'
        self.translate(self.target(arm, self.pull), max(1, int(np.ceil(self.pull/self.cfg['max_step_mm']))))
        self.stage = 'settle'
        w.steps(self.policy['stable_steps'])
        self.positions(self.pull)
        self.parked()
        self.sample('recovered', True, rows)
        ids = sorted(self.common[arm])
        after = self.raw[-1][0].reshape(-1, 3)
        transport = float(np.median((after[ids]-before[ids])@(-inward))*1000)
        strain = self.r['checkpoints']['recovered']['strain']
        event.update(end=len(self.raw)-1, strain_after=strain, transport_mm=transport, retained=ids)
        check(transport >= self.spec['transport_min_fraction']*self.pull, 'poor regrasp transport')
        check(abs(strain-self.before) <= self.policy['strain_recovery_tolerance'], 'strain not recovered')
        grip.capture(w, w.args.out, 'recovered')
        cut.overview(w, 'recovered')
        self.failed, self.stage, self.paused = None, 'active', False
        w.on_step = self.track
        event['resumed'] = True
        print('resume', arm, 'transport', transport, 'strain', strain, flush=True)


def run_trial(w, plan, report):
    trial = RegraspTrial(w, plan, report)
    try:
        trial.load()
        report['inward'] = w.u.tolist()
        report['origins'] = {a: trial.target(a, 0.).tolist() for a in cut.SIDES}
        trial.cut()
        check(len(report['decisions']) == 20, 'missing feedback windows')
        trial.release()
        check(report['scenario'] != 'open_drop', 'stop interlock did not fire')
        challenge = trial.policy['scenarios'][report['scenario']]
        events = report['events']
        check(len(events) == int(bool(challenge)), 'incorrect intervention count')
        if challenge:
            event = events[0]
            check(event['arm'] == challenge['arm'] and event['alarm']['state'] == challenge['expected']
                  and event['resumed'], 'incorrect alarm or incomplete recovery')
    except monitor.GripHold:
        if report['scenario'] != 'open_drop':
            raise
        alarm = report['monitor'][-1]
        check(len(trial.frames) == STOP['after_step'] and not report['events'] and trial.paused
              and not trial.port.closures and alarm['health'][STOP['arm']]['state'] == STOP['expected']
              and np.allclose(alarm['blade_rad'], STOP['cutter_rad'], atol=1e-6, rtol=0),
              'unexpected stop condition')
        report['phase'] = 'stopped'
    finally:
        w.hold()
        if report['phase'] == 'stopped':
            report['hold'] = dict(time_s=w.sim.getSimulationTime(), cutter_q=trial.port.q().tolist(),
                                  blade_rad=trial.port.grip().tolist())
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
    if report['phase'] == 'stopped':
        check(base.load(w.args.out/'final.json') == trial.initial and not report['tissue']['cut_events']
              and not report['tissue']['torn'], 'damage during stop')


def registration(a, saved):
    a.mode = 'feedback'
    r = tension.registration(a, saved)
    parent = base.load(PARENT)['feedback']['mechanics']
    check(parent['sources'] == r['hashes'], 'changed tension baseline')
    for path in (SPEC, Path(__file__), Path(monitor.__file__), PARENT):
        r['hashes'][path.name] = base.sha256(path)
    r.update(recovery=base.load(SPEC), scenario=a.challenge, events=[], monitor=[])
    if a.challenge == 'open_drop':
        r['stop_check'] = STOP
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24783)
    parser.add_argument('--scenario', dest='challenge', choices=[*base.load(SPEC)['scenarios'], 'open_drop'],
                        required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    a = parser.parse_args()
    check(a.host in ('127.0.0.1', 'localhost') and a.port in range(24780, 24784), 'local port required')
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    report = registration(a, saved)
    a.out = a.out or ROOT/'validation/task/bilateral_regrasp_v1'/a.run_id/a.challenge
    a.out.mkdir(parents=True, exist_ok=False)
    base.write(a.out/'protocol.json', report)
    print(a.challenge, a.out, flush=True)
    try:
        with grip.lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as instance:
            report['dedicated'] = instance
            client, sim = base.connect(a)
            try:
                w = cut.CutWorld(client, sim, a, cfg, mode='full')
                w.truth.strict = True
                report['controller_sha256'] = w.controller_sha256
                check(w.controller_sha256 == base.load(tension.PARENT)['controller_sha256'], 'staged physics drift')
                run_trial(w, plan, report)
            finally:
                base.stop_simulation(client, sim)
        report['passed'] = report['phase'] == 'complete'
        print(a.challenge, report['phase'], flush=True)
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        base.write(a.out/'result.json', report)


if __name__ == '__main__':
    main()
