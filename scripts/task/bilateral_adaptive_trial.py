"""Bilateral setup and first-increment traction checks before any cutting."""
from copy import deepcopy
import shutil

import numpy as np

import bilateral_adaptive_policy as policy
import run_bilateral_regrasp_v1 as live

base, grip, cut, check = live.base, live.grip, live.cut, live.check
SIDES = cut.SIDES


class AdaptiveTrial(live.RegraspTrial):
    def __init__(self, w, plan, report):
        super().__init__(w, plan, report)
        self.adapt = report['adaptation']
        self.grip = deepcopy(report['grip'])
        report['effective_grip'] = self.grip
        self.log = report['setup']
        for arm in SIDES:
            p = self.grip['arms'][arm]
            p['close_rad'] = policy.thickness_angle(self.adapt, p['close_rad'], self.grip['layer_m'])
        check(abs(self.adapt['probe_mm']-self.pull/4) < 1e-10, 'probe must match first preload increment')
        self.extra = []

    def interlock(self):
        w = self.w
        check(not self.port.closures and self.port.ready(), 'cutter left closed ready')
        with w.truth.purpose('safety_monitor'):
            stats = w.truth.tissue_stats()
            check(not stats['torn'] and not stats['cut_events'] and np.array_equal(
                w.call('tissueConstraints'), self.initial), 'damage during setup')
        with w.truth.purpose('tension_until_m6'):
            strain = w.cut_line_tension()
        check(w.cfg['tension']['low_strain'] <= strain <= w.cfg['tension']['high_strain'],
              'setup tension outside band')
        rcm = w.call('getRCMStats')
        check(all(not s['failures'] and not s['collision_blocks'] and s['max_drift_m'] <= .0005
                  for s in rcm), 'setup motion fault')
        return dict(t=w.sim.getSimulationTime(), strain=strain, q=self.port.q().tolist(),
                    blade=self.port.grip().tolist(), rcm=rcm, unchanged=True)

    def record_transition(self):
        w = self.w
        frame = self.interlock()
        nodes = grip.sheet(w).reshape(14, 24, 3)
        tcp = np.stack([grip.matrix(w, a+'_tcp') for a in SIDES])
        contacts = self.contacts()
        angles = {a: [w.sim.getJointPosition(w.by[n]) for n in w.arm_cfg[a]['grip_joints']] for a in SIDES}
        frame.update(contacts=contacts, angles=angles, stage=self.adjust_stage, arm=self.adjust_arm)
        self.extra.append((nodes.copy(), tcp))
        self.log['steps'].append(frame)
        for j, (a, sign) in enumerate(SIDES.items()):
            if a == self.adjust_arm and self.adjust_stage != 'unload':
                if self.adjust_stage in ('open', 'advance'):
                    check(not contacts[a], 'moving jaw still loaded')
                continue
            h = live.monitor.measure(nodes, tcp[j], contacts[a], self.refs[a], self.common[a],
                                     sign*w.u, w.v, 0 if sign == 1 else -1, self.grip['layer_m'],
                                     self.required, self.spec['depth_min_mm'], self.policy['slip_mm'])
            check(h['state'] == 'stable', a+' lost support during setup')
            self.common[a].intersection_update(h['retained'])
            check(np.linalg.norm(tcp[j, :, 3]-self.target(a, 0)) < 1e-5, 'unexpected grasper motion')

    def adjust(self, arm, kind):
        w = self.w
        self.interlock()
        self.adjust_arm = arm
        p = self.grip['arms'][arm]
        key = 'depth_mm' if kind == 'depth' else 'close_rad'
        actions = self.log['actions']
        value = policy.correction(self.adapt, kind, p[key], sum(e['kind'] == kind for e in actions))
        event = dict(kind=kind, arm=arm, previous=p[key], target=value, start=len(self.extra))
        actions.append(event)
        print('Adjust', self.r['scenario'], event, flush=True)
        w.on_step = self.record_transition
        try:
            if kind == 'probe':
                self.adjust_stage = 'unload'
                self.edges_pose(1.)
            self.adjust_stage = 'open'
            self.aperture_one(arm, self.grip['open_rad'])
            w.steps(2)
            p[key] = value
            if kind == 'depth':
                self.adjust_stage = 'advance'
                origin = grip.matrix(w, arm+'_tcp')[:, 3]
                for point in np.linspace(origin, self.target(arm, 0), 3)[1:]:
                    grip.pose(w, arm, point, self.axis[arm], self.normal)
                    check(np.linalg.norm(grip.matrix(w, arm+'_tcp')[:, 3]-point) < 1e-5, 'entry readback')
                    w.steps(2)
            self.adjust_stage = 'close'
            for angle in (.035, .020, .016, p['close_rad']):
                self.aperture_one(arm, angle)
                w.steps(2)
            event['end'] = len(self.extra)
            self.positions(0.)
        finally:
            w.on_step = None

    def reference(self, contacts):
        self.refs = {a: live.monitor.reference(cs) for a, cs in contacts.items()}
        self.common = {a: set(ref) for a, ref in self.refs.items()}

    def qualify_depth(self):
        entry = self.interlock()
        entry['contacts'] = self.contacts()
        self.r['checkpoints']['entry'] = entry
        entry['audit'] = {a: grip.audit_patch(self.w, a, entry['contacts'][a], self.grip,
                                              self.w.args.out/f'{a}_entry.npz') for a in SIDES}
        self.reference(entry['contacts'])
        measured = {a: entry['audit'][a]['deepest_contact_mm'] for a in SIDES}
        side = policy.deficient(measured, self.spec['depth_min_mm'])
        if side:
            self.adjust(side, 'depth')

    def probe(self, attempt):
        name = f'candidate_{attempt}'
        self.sample(name, True, 0)
        candidate = self.r['checkpoints'][name]
        self.reference(candidate['contacts'])
        before = grip.sheet(self.w)
        self.phase('preload')
        self.w.on_step = self.track
        self.edges_pose(1., self.r['pull_m']/4)
        self.positions(self.adapt['probe_mm'])
        self.interlock()
        moved = {a: policy.transport(before, self.raw[-1][0], sorted(self.common[a]), sign*self.w.u)
                 for a, sign in SIDES.items()}
        side = policy.deficient(moved, self.adapt['probe_mm']*self.spec['transport_min_fraction'])
        self.log['probes'].append(dict(name=name, moved_mm=moved, deficient=side))
        if not side:
            # Promote the exact pre-probe evidence. The first two monitored
            # physics ticks remain part of the 128-tick accepted preload.
            self.r['checkpoints']['closed'] = candidate
            for a in SIDES:
                shutil.copyfile(self.w.args.out/f'{a}_{name}.npz', self.w.args.out/f'{a}_closed.npz')
            return before
        self.w.on_step = None
        check(attempt == 0, 'repeat probe transfer failed')
        self.log['rejected_probe'] = dict(monitor=self.r['monitor'], tracking=self.r['tracking'])
        self.log['steps'].extend([dict(stage='probe', t=f['time_s']) for f in self.r['monitor']])
        self.extra.extend(self.raw)
        self.r['monitor'], self.r['tracking'], self.raw, self.frames = [], [], [], []
        self.adjust(side, 'probe')
        return None

    def load(self):
        w = self.w
        self.phase('prepare')
        check(w.check_roles()[0] and w.call('homeRCM') is True, 'role/home refused')
        w.steps(20)
        for q in w.task['planning']['command_sequence_checked'][:2]:
            check(w.call('setRCMTarget', w.index[w.cutter], *q) is True, 'ready refused')
        w.steps(30)
        check(w.command(w.view, *self.plan['views']['ecm_work'], 25) and w.jaws_closed(), 'initial pose')
        ready = np.asarray(self.plan['fixture_geometry']['ready_q'])
        base.place_sheet(w, self.plan['fixture_geometry'])
        self.initial = w.call('tissueConstraints')
        base.write(w.args.out/'uncut.json', self.initial)
        self.port = base.LivePort(w, w.args, self.plan, self.r, self.spec['goal_rows'], ready,
                                  cut.DamageBaseline(self.initial))
        check(self.port.ready(), 'ready readback')
        with w.truth.purpose('retractor_planning'):
            nodes = w.nodes().copy()
        self.normal = np.cross(w.u, w.v)
        self.edge, self.axis = {}, {}
        for arm, sign in SIDES.items():
            grip.hide_tcp(w, arm)
            p = self.grip['arms'][arm]
            t = np.deg2rad(p['angle_deg'])
            self.axis[arm] = sign*w.u*np.cos(t)+w.v*np.sin(t)
            self.edge[arm] = nodes[6:8, 0 if sign == 1 else -1].mean(0)+.001*(p['shift_mm']*w.v-.05*self.normal)
        self.aperture(self.grip['open_rad'])
        self.edges_pose(0)
        for arm in SIDES:
            handles = [w.by[arm+'_'+part] for part in grip.FACES]
            check(w.call('configureContact', w.index[arm], *handles, self.grip['layer_m'],
                         self.grip['friction']) is True, 'contact configuration failed')
        w.steps(2)
        self.sample('outside', False, 0)
        for f in (.25, .5, .75, 1.):
            self.edges_pose(f)
        self.sample('open', False, 0)
        for angle in (.035, .020, .016, None):
            self.aperture(angle)
        self.qualify_depth()
        before = self.probe(0)
        if before is None:
            before = self.probe(1)
        for k in range(2, 5):
            self.edges_pose(1., self.r['pull_m']*k/4)
        w.steps(30)
        self.port.safe()
        w.steps(self.grip['hold_steps']-30)
        self.sample('loaded', True, 0)
        self.r['preload_ids'] = {a: sorted(ids) for a, ids in self.common.items()}
        after = grip.sheet(w)
        for arm, sign in SIDES.items():
            ids = sorted(self.common[arm])
            delta = float(np.median((after[ids]-before[ids])@(-sign*w.u)))
            self.r['transport_mm'][arm] = delta*1000
            check(delta >= self.spec['transport_min_fraction']*self.r['pull_m'], arm+' excessive slip')
        check(self.port.ready() and self.port.safe(), 'preload gate')
        cut.overview(w, '01_loaded')


def run_trial(w, plan, report):
    trial = AdaptiveTrial(w, plan, report)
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
