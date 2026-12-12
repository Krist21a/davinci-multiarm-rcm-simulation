"""Phase 2.3 paired lateral retraction during the closed-cutter review windows."""
import argparse
from pathlib import Path

import numpy as np

import bilateral_tension_policy as policy
import run_bilateral_cut_v1 as cut
import verify_bilateral_cut_v1 as previous

ROOT, base, grip, check = cut.ROOT, cut.base, cut.grip, cut.check
SPEC = ROOT/'config/task/bilateral_tension_v1.json'
PARENT = ROOT/'validation/task/bilateral_cut_v1/summary.json'


def joint_solution(w, arm, point, axis, normal):
    q, state = w._tool_q(arm)
    fk = w._tool_fk(arm)
    solution = grip.tool_pose.solve(fk, q, w._tool_limits(arm, state), point, axis, np.cross(normal, axis),
                                    yaw_col=0, iters=25, tol_p=2e-6, tol_axis=.001)
    q = solution['q']
    m = fk(q)
    check(solution['converged'] and np.linalg.norm(point-m[:, 3]) < 1e-5
          and m[:, 1]@normal > .9999 and m[:, 2]@axis > .9999, arm+' correction unreachable')
    return q


class TensionTrial(cut.Trial):
    def __init__(self, w, plan, report):
        super().__init__(w, plan, report)
        self.cfg = report['control']
        self.pull = report['pull_m']*1000
        self.entry = None
        self.tick = 0
        self.frames = []

    def phase(self, name):
        self.tick = 0
        super().phase(name)

    def move(self, q, closed=True):
        super().move(q, closed)
        if self.entry is None:
            check(closed and self.port.closures == 0, 'missing closed entrance')
            self.entry = q.copy()

    def parked(self):
        p = self.port
        check(self.entry is not None and p.closed() and np.allclose(p.q(), self.entry, atol=1e-6, rtol=0),
              'feedback requires closed cutter at entrance')
        check(p.safe() and self.r['phase'] == 'review_'+str(self.spec['targets'][p.closures-1])
              and 1 <= p.closures <= 4, 'review interlock')

    def target(self, arm, mm):
        depth = self.grip['arms'][arm]['depth_mm']
        return self.edge[arm]+(depth-mm)*.001*cut.SIDES[arm]*self.w.u

    def positions(self, mm):
        actual = {}
        for arm in cut.SIDES:
            m = grip.matrix(self.w, arm+'_tcp')
            check(np.linalg.norm(m[:, 3]-self.target(arm, mm)) <= .00001
                  and m[:, 1]@self.normal > .9999 and m[:, 2]@self.axis[arm] > .9999,
                  arm+' pose readback mismatch')
            actual[arm] = m[:, 3].tolist()
        return actual

    def update(self, frame):
        self.parked()
        w = self.w
        stamp = w.sim.getSimulationTime()
        item = policy.decision(self.cfg, self.r['mode'], self.pull, frame['strain'])
        item.update(step=len(self.r['tracking']), tick=self.tick, closures=self.port.closures,
                    tcp_before=self.positions(self.pull), commands={}, accepted=[])
        self.r['decisions'].append(item)
        if item['delta_mm'] != 0:
            # Both IK checks precede any write. Neither command advances the
            # simulator. A refusal aborts the trial without another physics step.
            for arm in cut.SIDES:
                q = joint_solution(w, arm, self.target(arm, item['after_mm']), self.axis[arm], self.normal)
                item['commands'][arm] = q.tolist()
            for arm, q in item['commands'].items():
                check(w.tool_command(arm, q, n=0), arm+' correction refused')
                item['accepted'].append(arm)
                check(np.allclose(w._tool_q(arm)[0], q, atol=1e-6, rtol=0), arm+' joint mismatch')
        item['tcp_after'] = self.positions(item['after_mm'])
        self.parked()
        check(stamp == w.sim.getSimulationTime(), 'asynchronous corrections')
        self.pull = item['after_mm']

    def track(self):
        super().track()
        self.tick += 1
        frame = self.r['tracking'][-1]
        with self.w.truth.purpose('strain_audit'):
            nodes = self.w.nodes()
        # Save both columns. The audit can recompute the moving observation
        # and the fixed bond directly, without trusting the controller log.
        centre = nodes[:, 11:13].copy()
        self.frames.append(centre)
        row = self.cfg['sentinel_row']
        frame.update(tick=self.tick, pull_mm=self.pull, time_s=self.w.sim.getSimulationTime(),
                     fixed_strain=float(np.linalg.norm(centre[row, 1]-centre[row, 0])/self.w.cutline_rest_m[row]-1))
        if frame['phase'].startswith('review_'):
            if self.tick in self.cfg['review_ticks']:
                self.update(frame)
            if self.tick == 30:
                self.parked()
                self.positions(self.pull)
                print('review', self.port.closures, 'strain', round(frame['strain'], 6),
                      'pull mm', round(self.pull, 5), flush=True)


def run_trial(w, plan, report):
    trial = TensionTrial(w, plan, report)
    try:
        trial.load()
        report['inward'] = w.u.tolist()
        report['origins'] = {a: trial.target(a, 0.).tolist() for a in cut.SIDES}
        trial.cut()
        check(len(report['decisions']) == 20, 'missing feedback windows')
        trial.release()
    finally:
        w.hold()
        if trial.frames:
            np.savez_compressed(w.args.out/'centre.npz', centre=np.asarray(trial.frames), rest=w.cutline_rest_m)
            report['centre_sha256'] = base.sha256(w.args.out/'centre.npz')
        if w.sheet_origin is not None:
            with w.truth.purpose('scoring'):
                base.write(w.args.out/'final.json', w.call('tissueConstraints'))
                report['tissue'] = w.truth.tissue_stats()
            report.update(truth=w.truth.reads_by_purpose, rcm=w.call('getRCMStats'))


def registration(a, saved):
    parent = base.load(PARENT)
    hashes = dict(parent['sources'])
    for name, pin in hashes.items():
        paths = [ROOT/d/name for d in ('config/task', 'scripts/task', 'src/tissue', 'scenes')]
        check(any(p.is_file() and base.sha256(p) == pin for p in paths), 'Phase 2.2 drift: '+name)
    check(base.sha256(Path(previous.__file__)) == parent['verifier_sha256'], 'parent verifier drift')
    check(a.scene.name in hashes and base.sha256(a.scene) == hashes[a.scene.name]
          and saved['pull_per_arm_m'] == .0002, 'changed scene or preload')
    for path in (Path(__file__), Path(policy.__file__), SPEC, PARENT, Path(previous.__file__)):
        hashes[path.name] = base.sha256(path)
    return dict(passed=False, phase='start', protocol=base.load(cut.SPEC), grip=base.load(grip.SPEC),
                pull_m=saved['pull_per_arm_m'], hashes=hashes, checkpoints={}, tracking=[], transport_mm={},
                moves=[], room_mm=[], control=base.load(SPEC), mode=a.mode, decisions=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24783)
    parser.add_argument('--mode', choices=['fixed', 'feedback'], required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    a = parser.parse_args()
    check(a.host in ('127.0.0.1', 'localhost') and a.port in range(24780, 24784), 'local port required')
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    report = registration(a, saved)
    a.out = a.out or ROOT/'validation/task/bilateral_tension_v1'/a.run_id/a.mode
    a.out.mkdir(parents=True, exist_ok=False)
    base.write(a.out/'protocol.json', report)
    print(a.mode, a.out, flush=True)
    try:
        with grip.lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as instance:
            report['dedicated'] = instance
            client, sim = base.connect(a)
            try:
                w = cut.CutWorld(client, sim, a, cfg, mode='full')
                w.truth.strict = True
                report['controller_sha256'] = w.controller_sha256
                check(w.controller_sha256 == base.load(PARENT)['controller_sha256'], 'staged physics drift')
                run_trial(w, plan, report)
            finally:
                base.stop_simulation(client, sim)
        report['passed'] = True
        print('Mechanical run complete', a.mode, flush=True)
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        base.write(a.out/'result.json', report)


if __name__ == '__main__':
    main()
