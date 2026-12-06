"""M6 development only. Stage the frozen M5-v4 coupon on a dedicated instance."""
import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/s) for s in ('vision', 'learn', 'analysis', 'build')]
import m6_hinge_feedback as feedback
import m6_hinge_support as support
import m6_hinge_view_v2 as view_v2
import run_m5_v4_hinge_closed_loop_v3 as parent
from run_m5_v4_hinge_closed_loop_v3 import base, check, load, old, sha256, term, verify, write

PLAN = ROOT/'config/task/m6_hinge_dev_v1.json'
V2 = ROOT/'config/task/m6_hinge_dev_v2.json'
V3 = ROOT/'config/task/m6_hinge_support_v3.json'


def protocol(version):
    plan = load(PLAN)
    if version in ('v2','v3'):
        plan.update(load(V2))
    if version == 'v3':
        plan.update(load(V3))
    return plan


class Stress:
    """Physical harness; the policy never receives the case, injected vector or obstacle pose."""
    def __init__(self, case):
        self.case = case
        self.handle = None
        self.exposures = 0

    def inject(self, port):
        w, event = port.w, port.report['event']
        event.update(case=self.case, closures=port.closures, closed=port.stationary())
        if self.case == 'relax_large':
            event['arms'] = {}
            for arm in (w.primary, w.assist):
                port.guard(recovering=True)
                ok = w.retract(arm, -.0015)
                event['arms'][arm] = dict(accepted=ok, step_m=-.0015)
                check(ok, 'relax_large injection refused')
        elif self.case == 'view_bias':
            q = np.array(w.target_of(w.view)) + [-2.5, -1., 0.]
            port.ecm(q)
            event['actual_ecm'] = w.target_of(w.view)
        elif self.case.startswith('occlusion_'):
            f = port.capture(False)
            mk = port.report['captures'][port.optics.phase]['v3_marker']
            check(mk['valid'], 'no current distal ray for physical challenge')
            ray = np.r_[(np.array(f.depth.shape[::-1])/2-mk['distal_uv']-.5)/f.focal, 1.]
            self.origin = f.t + f.R @ (.035*ray)
            self.axis = f.R[:, 0].copy()
            s = w.sim
            self.handle = s.createPrimitiveShape(s.primitiveshape_spheroid, [.004]*3, 0)
            s.setObjectInt32Param(self.handle, s.shapeintparam_static, 1)
            s.setObjectInt32Param(self.handle, s.shapeintparam_respondable, 0)
            s.setObjectPosition(self.handle, -1, self.origin.tolist())
            event['positions'] = [self.origin.tolist()]

    def before_work(self, port):
        if self.handle is not None and self.case == 'occlusion_moving':
            i = self.exposures % 12
            offset = .0004*(3-abs((i+3) % 12-6))
            point = self.origin + offset*self.axis
            port.w.sim.setObjectPosition(self.handle, -1, point.tolist())
            port.report['event']['positions'].append(point.tolist())
            self.exposures += 1


class Port(parent.Port):
    def __init__(self, *args, plan):
        super().__init__(*args)
        self.views = dict(self.views)
        self.tc, self.cc = plan['traction'], plan['camera']
        self.stress = Stress(self.case)
        self.reference = self.anchor = None
        self.outboard = plan['id'] == 'm6_hinge_support_v3'
        self.constrained = self.outboard or plan['id'] == 'm6_hinge_dev_v2'
        self.marker_offsets = None
        self.travel = 0.
        self.corrections = 0
        self.observation = None

    def guard(self, recovering=False):
        """Isolated, veto-only M5 mechanics. No strain returned to either feedback law."""
        try:
            return self._guard(recovering)
        except (RuntimeError, ValueError) as exc:
            self.report['mechanical_veto'] = str(exc)
            raise

    def _guard(self, recovering):
        w = self.w
        check(w.truth.strict, 'strict sensing boundary required')
        with w.truth.purpose('safety_monitor'):
            tissue = w.truth.tissue_stats()
            damage = self.baseline.score(w.call('tissueConstraints'))
            # This monitor may stop an unsafe run. It cannot request or size an action.
            value = w.cut_line_tension()
        band = w.cfg['tension']
        check(np.isfinite(value) and value <= band['high_strain'], 'model upper-band veto')
        if not recovering:
            check(value >= band['low_strain_after_cut_start' if self.closures else 'low_strain'],
                  'model lower-band veto')
        else:
            check(self.stationary(), 'support recovery outside closed entrance')
        check(tissue['exists'] and not tissue['torn'] and base.within_envelope(damage, 9),
              'tear or structural damage veto')
        check(all(tissue['grasped'].get(k, 0) >= w.cfg['grasp']['min_nodes']
                  for k in (w.primary, w.assist)), 'grasp veto')
        stats = w.call('getRCMStats')
        check(len(stats) == 4 and all(s['failures'] == s['collision_blocks'] == 0
              and s['max_drift_m'] <= .0005 for s in stats), 'RCM or collision veto')
        check(self.closed() or np.allclose(self.grip(), .5, atol=1e-6, rtol=0), 'indeterminate jaws')
        return True

    def safe(self):
        return self.guard()

    def ecm(self, target):
        w = self.w
        check(self.closed() and self.safe(), 'camera requires safe closed hold')
        before = self.q()
        check(w.command(w.view, *target, 25), 'guarded ECM command refused')
        actual = w.target_of(w.view)
        check(self.closed() and self.safe() and np.allclose(before, self.q(), rtol=0, atol=1e-6)
              and np.allclose(actual, target, atol=1e-6, rtol=0), 'ECM readback veto')
        self.views['ecm_work'] = list(actual)

    def capture(self, narrow):
        if narrow:
            return super().capture(True)
        moved = False
        while True:
            self.stress.before_work(self)
            f = super().capture(False)
            meta = self.report['captures'][self.optics.phase]
            obs = feedback.features(f, meta['v3_marker'], self.tc['station_rows'])
            if self.outboard:
                obs['inner_rims'] = obs['spans']
                obs['spans'] = support.contact_chords(f, self.tc['station_rows'])
            if self.reference is None:
                check(self.ready() and len(obs['spans']) >= self.tc['min_pairs'] and obs['marker_ok'],
                      'loaded optical reference unavailable')
                self.reference, self.anchor = obs['spans'].copy(), obs['center'].copy()
            meta['feedback'] = obs
            q = np.asarray(self.w.target_of(self.w.view))
            rig = self.w.arm_cfg[self.w.view]
            if self.constrained:
                request, self.marker_offsets = view_v2.steer(f, obs, meta['v3_marker'], self.marker_offsets,
                                                            self.anchor, q, rig, self.cc)
            else:
                request = feedback.view_error(obs, self.anchor, self.cc)
            if request is None:
                self.observation = obs
                if moved:
                    self.report['camera'][-1]['reacquired_tick'] = f.tick
                return f
            check(self.closed() and self.corrections < self.cc['max_updates'],
                  'ECM requested with open jaws or exhausted budget')
            delta = request[2] if self.constrained else feedback.camera_step(f, obs, request, q, rig, self.cc)
            record = dict(tick=f.tick, mode=request[0], error_px=request[1], before=q, delta_deg=delta,
                          accepted=False, closed=True)
            self.report['camera'].append(record)
            self.corrections += 1
            self.ecm(q + np.r_[delta, 0.])
            record['accepted'] = True
            moved = True

    def alternative(self):
        raise ValueError('primary narrow UNKNOWN; no qualified alternate withdrawal permit')

    def wait_available(self):
        return False  # Never remove an obstacle in response to an abstention.

    def at_review(self, bites):
        check(self.stationary() and bites == self.closures == 1+sum(
            d['verdict'] == 'BELOW' for d in self.report['receipts'].values()), 'unbound review')
        if bites == 2 and not self.injected:
            self.injected = True
            self.safe()
            self.stress.inject(self)

    def sample_load(self):
        self.guard(recovering=True)
        f = self.capture(False)
        err = feedback.deficit(self.reference, self.observation['spans'], self.tc)
        self.report['load'].append(dict(tick=f.tick, deficit_m=err, travel_m=self.travel,
                                        closed=self.stationary()))
        return err

    def hold_status(self):
        self.error = self.sample_load()
        if self.error > self.tc['deadband_m']:
            return 'RECOVER_TENSION'
        self.safe()
        return 'READ'

    def recover(self, state):
        check(state == 'RECOVER_TENSION', 'unsupported recovery')
        while len(self.report['traction']) < self.tc['updates']:
            step = feedback.pull_step(self.error, self.travel, self.tc)
            count = int(np.ceil(step/self.tc['max_slew_m']))
            check(count > 0, 'no fresh traction request')
            batch = dict(tick=self.optics.tick, error_m=self.error, step_m=step, microsteps=count, commands=[])
            self.report['traction'].append(batch)
            for _ in range(count):
                for arm in (self.w.primary, self.w.assist):
                    self.guard(recovering=True)
                    ok = self.w.retract(arm, step/count)
                    batch['commands'].append(dict(arm=arm, accepted=ok))
                    check(ok, 'guarded proportional pull refused')
            self.travel += step
            self.error = self.sample_load()
            if abs(self.error) <= self.tc['deadband_m']:
                self.safe()
                return
        raise ValueError('optical tension feedback budget exhausted')


def episode(w, a, cfg, saved, r, plan):
    check(w.truth.strict and w.controller_sha256 == load(term.REF/'run.json')['controller_sha256'],
          'unregistered hinge stage')
    check(w.check_roles()[0] and w.call('homeRCM') is True, 'role/home veto')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:
        check(w.call('setRCMTarget', w.index[w.cutter], *q) is True, 'ready approach refused')
    w.steps(30)
    check(w.command(w.view, *cfg['views']['ecm_work'], 25) and w.jaws_closed(), 'initial view/jaws')
    ready = w._tool_q(w.cutter)[0].copy()
    check(np.array_equal(ready, cfg['fixture_geometry']['ready_q']), 'ready mismatch')
    r['ready_q'] = ready.tolist()
    base.place_sheet(w, cfg['fixture_geometry'])
    with w.truth.purpose('safety_monitor'):
        uncut = w.call('tissueConstraints')
    write(a.out/'uncut.json', uncut)
    r['uncut_sha256'] = sha256(a.out/'uncut.json')
    for arm in (w.primary, w.assist):
        ok, why = w.grasp(arm, w.grasp_points[arm])
        check(ok, why)
    for arm in (w.primary, w.assist):
        check(w.retract(arm, saved['pull_per_arm_m']), 'fixture loading refused')
    w.steps(30)
    # The M5 parent constructor accepts rest/loaded targets. Neither is available to M6.
    port = Port(w, a, cfg, r, ready, base.DamageBaseline(uncut), None, None, plan=plan)
    fsm = old.FSM(parent.World(port, 9, a.model))
    try:
        fsm.run()
    finally:
        w.hold()
        with w.truth.purpose('scoring'):
            write(a.out/'final.json', w.call('tissueConstraints'))
            r['tissue'] = w.truth.tissue_stats()
        r.update(state=fsm.state, reason=fsm.reason, closures=port.closures, closed=port.closed(),
                 ready=port.ready(), q=port.q().tolist(), truth=w.truth.reads_by_purpose,
                 final_sha256=sha256(a.out/'final.json'), rcm=w.call('getRCMStats'))


def register(folder, version):
    plan = protocol(version)
    verify(parent.OUT/'registration.json', plan['parent_registration_sha256'])
    matrix = load(verify(parent.OUT/'matrix.json', plan['parent_matrix_sha256']))
    check(matrix['all_passed'], 'M5-v4 predecessor not complete')
    inherited = parent.lock()['sources']
    sources = dict(inherited)
    files = [PLAN, Path(__file__).resolve(), Path(feedback.__file__), ROOT/'scripts/analysis/score_m6_hinge_dev.py',
             ROOT/'scripts/tests/test_m6_hinge_feedback.py', parent.OUT/'matrix.json', parent.OUT/'registration.json']
    if version in ('v2','v3'):
        prev = ROOT/'validation/task/m6_hinge_dev_v1/matrix.json'
        check(load(verify(prev, plan['previous_matrix_sha256']))['cases']['occlusion_persistent']['reason'] ==
              'guarded ECM command refused', 'missing v1 mechanical stop')
        files.extend((V2, Path(view_v2.__file__), prev))
    if version == 'v3':
        screen = ROOT/'validation/task/m6_hinge_support_screen_v3'
        decision = load(verify(screen/'decision.json', '33ca4f2b50388d5e3592e45e48ddda196559685ffb8390a66d87d44466421f8d'))
        binding = load(verify(screen/'registration.json', decision['registration_sha256']))
        check(decision['passed'] and binding['plan'] == load(V3), 'outboard contact screen refused')
        for name, pin in binding['input_hashes'].items():
            verify(ROOT/name, pin)
        files.extend((V3, Path(support.__file__), screen/'decision.json', screen/'registration.json',
                      ROOT/'scripts/tests/test_m6_hinge_support.py', ROOT/'scripts/analysis/screen_m6_hinge_support.py'))
    for p in files:
        sources[p.relative_to(ROOT).as_posix()] = sha256(p)
    folder.mkdir(exist_ok=False)
    write(folder/'registration.json', dict(plan=plan, sources=sources))


def collect(a, folder, case):
    a = copy(a)  # The parent staging API rewrites a.out to the case subdirectory.
    reg = folder/'registration.json'
    seal = load(reg)
    for k, h in seal['sources'].items():
        verify(ROOT/k, h)
    plan = seal['plan']
    check(plan == protocol(a.version), 'plan drift')
    for prev in plan['order'][:plan['order'].index(case)]:
        d = load(folder/prev/'decision.json')
        verify(folder/prev/'run.json', d['run_sha256'])
        check(d['passed'] if prev == 'nominal' else d['mechanically_safe'], 'batch interlock: '+prev)
    a.case, a.variant, a.out = 'nominal', 'transverse_hinge_v1', folder/case
    cfg, task, saved, _ = base.prepare(a)
    check(a.launch_simulator.is_file() and not base.listening(), 'dedicated instance unavailable')
    a.out.mkdir(exist_ok=False)
    (a.out/'scoring').mkdir()
    r = dict(case=case, run_id=a.run_id, registration_sha256=sha256(reg), controller=plan['id'],
             event={}, trace=[], camera=[], load=[], traction=[], captures={}, moves=[], receipts={},
             review_sidecars={}, scoring_sidecars={}, error=None)
    try:
        with base.dedicated(a):
            client, sim = base.connect(a)
            try:
                w = term.Acquisition(client, sim, a, task, mode='full')
                w.truth.strict = True
                episode(w, a, cfg, saved, r, plan)
            finally:
                check(base.stop_simulation(client, sim) is not False, 'simulation stop refused')
    except Exception as exc:
        r['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        r['port_free'] = not base.listening()
        write(a.out/'run.json', r)
    print(case, r.get('state'), r.get('reason'), r['error'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24763)
    parser.add_argument('--out', type=Path, required=True, help='fresh matrix root')
    parser.add_argument('--version', choices=('v1', 'v2', 'v3'), default='v2')
    parser.add_argument('--case', choices=load(PLAN)['order'])
    parser.add_argument('--launch-simulator', type=Path)
    args = parser.parse_args()
    if args.case:
        from score_m6_hinge_dev import score
        if not args.launch_simulator:
            parser.error('--case requires --launch-simulator')
        collect(args, args.out, args.case)
        raise SystemExit(0 if score(args.out, args.case) else 1)
    register(args.out, args.version)
