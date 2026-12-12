"""Three-arm mechanical integration. Fresh, truth-guided trial on an unmarked sheet."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

import run_bilateral_grip_v1 as grip
import run_m5_v4_bend_terminal_v1 as terminal
from seam_damage_v2 import DamageBaseline, exact_endpoint, within_envelope
from sim_world import SimWorld, sweep_projection

ROOT, base, check = grip.ROOT, grip.base, grip.check
SPEC = ROOT/'config/task/bilateral_cut_v1.json'
RIM = ROOT/'src/tissue/bilateral_cut_rim_v1.lua'
SIDES = grip.SIDES


def stage(native):
    """Keep native blade sweeps. Close the rim only on exposed live triangle edges."""
    source = grip.stage(native)
    start, stop = '        for i=0,T.nu-2 do side', '        indices[2]=rim'
    check(source.count(start) == source.count(stop) == 1, 'unexpected layer renderer')
    return source[:source.index(start)] + RIM.read_text(encoding='ascii') + source[source.index(stop):]


class CutWorld(terminal.Acquisition):
    on_step = None

    def start(self):
        check(self.controller_sha256 == grip.bend.NATIVE, 'native source changed')
        sim = self.sim
        code = stage(sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n'))
        sim.setStringProperty(self.ctrl, 'code', code)
        check(sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n') == code, 'stage mismatch')
        self.controller_sha256 = hashlib.sha256(code.encode()).hexdigest()
        SimWorld.start(self)

    def steps(self, n):
        for _ in range(n):
            super().steps(1)
            if self.on_step:
                self.on_step()


def inspect_edges(baseline, table, stats, closures, goal):
    """Reject even partial damage outside the central column of the target rows."""
    state = baseline.score(table)
    check(within_envelope(state, goal) and state['farthest_partial_row_end'] <= goal,
          'damage envelope exceeded')
    for a, b, live in np.asarray(table).reshape(-1, 3):
        if not live:
            lo, hi = sorted((a, b))
            check(lo % 24 == 11 and hi-lo in (1, 25), f'off-centre loss {lo}-{hi}')
    events = stats['cut_events']
    check(stats['torn'] == 0 and stats['cut']+stats['seam_releases'] == state['newly_dead_edges'],
          'unexplained damage or tear')
    check(len(events) == closures and sum(e['constraints'] for e in events) == stats['cut']
          and all(e['arm'] == 'psm2' and e['constraints'] > 0 and abs(e['from_angle']-.5) <= 1e-6
                  and abs(e['to_angle']) <= 1e-6 for e in events), 'unexpected blade event')
    return {k: state[k] for k in ('prefix_rows', 'farthest_row_end', 'farthest_partial_row_end', 'newly_dead_edges')}


def observe_support(nodes, contacts, u, v, thickness, required, depth, common):
    details = {}
    for arm, sign in SIDES.items():
        items = contacts[arm]
        ids = [c['node'] for c in items]
        check(len(set(ids)) == len(ids) and all(0 <= i < 13*24 for i in ids), 'invalid node IDs')
        common[arm].intersection_update(ids)
        check(len(common[arm]) >= required, arm+' lost continuous support')
        for c in items:
            y = c['local_xyz'][1]
            check(0 < y-c['lower'] < thickness/2 and 0 < c['upper']-y < thickness/2,
                  arm+' missing opposing compression')
        edge = nodes[:, 0 if sign == 1 else -1]
        deepest = float(grip.audit.edge_depths(edge, nodes.reshape(-1, 3)[ids], sign*u, v).max())
        check(deepest >= depth, f'{arm} shallow bite {deepest:.4f} mm')
        details[arm] = dict(ids=ids, deepest_mm=deepest)
    return details


def aim(nodes, target, model, u, v, offset_mm):
    # The calibrated hinge is offset along local X. Align the actual pivot-to-tip
    # segment with the material direction, accounting for this lateral offset.
    pivot = model.blade_local()[0][0]
    t = np.arctan2(pivot[0], -pivot[2])
    z = np.cos(t)*v - np.sin(t)*u
    x = -np.cos(t)*u - np.sin(t)*v
    p = .5*(nodes[target-1, 11] + nodes[target, 12]) - offset_mm*.001*v
    return p, z, x


def check_sweep(w, nodes, target, expected):
    tip = grip.matrix(w, w.cutter+'_tcp')[:, 3]
    check(np.linalg.norm(tip-expected) < .00005, 'fresh tip position outside tolerance')
    bounds = []
    for name in w.arm_cfg[w.cutter]['grip_joints']:
        m = grip.matrix(w, name)
        delta = tip-m[:, 3]
        check(delta@w.v/np.linalg.norm(delta) > .999 and abs(m[:, 2]@w.u) > .98,
              'blade direction or hinge mismatch')
        bounds.append(sweep_projection(m[:, 3], m[:, 2], tip, w.v))
    # First transverse bond which must survive. Include the stock 0.3 mm radius.
    room = float(np.min(nodes[target, 11:13]@w.v)-max(bounds)-.0003)
    check(room > 0, f'insufficient sweep room {room*1000:.4f} mm')
    return room*1000


def overview(w, name):
    """Render the actual moving sheet and three arms, without advancing a frame."""
    s = w.sim
    stamp = s.getSimulationTime()
    # Diagnostic slab around the coupon. Keep the open blades in frame and
    # exclude foreground anatomy without editing object properties.
    sensor = s.createVisionSensor(1+2+4+128, [1200, 840, 0, 0],
        [.045, .059, float(np.deg2rad(38)), .001, 0, 0, .08, .1, .12, 0, 0])
    try:
        centre = w.sheet_origin+.007*w.v
        for side, suffix in [(-1, ''), (1, '_reverse')]:
            z = side*np.cross(w.u, w.v)
            m = np.column_stack((side*w.u, w.v, z, centre-.052*z))
            s.setObjectMatrix(sensor, -1, m.ravel().tolist())
            s.handleVisionSensor(sensor)
            rgb, res = s.getVisionSensorImg(sensor)
            img = np.frombuffer(bytes(rgb), np.uint8).reshape(res[1], res[0], 3)[::-1]
            Image.fromarray(img).save(w.args.out/(name+suffix+'.png'))
    finally:
        s.removeObjects([sensor])
    check(stamp == s.getSimulationTime(), 'sensor advanced simulation')


class Trial:
    def __init__(self, w, plan, report):
        self.w, self.plan, self.r = w, plan, report
        self.spec, self.grip = report['protocol'], report['grip']
        self.required = w.cfg['grasp']['min_nodes']
        self.common = None

    def phase(self, name):
        self.r['phase'] = name
        print(name, flush=True)

    def contacts(self):
        return {arm: self.w.call('getBilateralContacts', self.w.index[arm]) for arm in SIDES}

    def sample(self, name, holding, expected=None):
        w = self.w
        with w.truth.purpose('safety_monitor'):
            stats = w.truth.tissue_stats()
            edges = w.call('tissueConstraints')
        state = inspect_edges(self.port.baseline, edges, stats, self.port.closures, self.spec['goal_rows'])
        if expected is not None:
            check(exact_endpoint(state, expected), f'{name}: expected {expected}, got {state}')
        rcm = w.call('getRCMStats')
        check(all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005
                  for s in rcm), 'motion or RCM fault')
        contacts = self.contacts()
        counts = {a: len(cs) for a, cs in contacts.items()}
        with w.truth.purpose('tension_until_m6'):
            strain = w.cut_line_tension()
        record = dict(edges=state, counts=counts, strain=strain, stats=stats, rcm=rcm,
                      t=w.sim.getSimulationTime(), closures=self.port.closures)
        self.r['checkpoints'][name] = record
        print(name, counts, state, 'strain', round(strain, 5), flush=True)
        if holding:
            record['contacts'] = contacts
            record['audit'] = {a: grip.audit_patch(w, a, contacts[a], self.grip, w.args.out/f'{a}_{name}.npz')
                               for a in SIDES}
            check(all(item['deepest_contact_mm'] >= self.spec['depth_min_mm'] for item in record['audit'].values()),
                  'insufficient audited depth')
        else:
            check(not any(counts.values()), 'residual contact')
        return edges

    def track(self):
        w = self.w
        with w.truth.purpose('contact_monitor'):
            nodes = w.nodes()
            stats = w.truth.tissue_stats()
        check(stats['torn'] == 0, 'tear during '+self.r['phase'])
        item = observe_support(nodes, self.contacts(), w.u, w.v, self.grip['layer_m'], self.required,
                               self.spec['depth_min_mm'], self.common)
        with w.truth.purpose('tension_until_m6'):
            item['strain'] = w.cut_line_tension()
        tension = w.cfg['tension']
        low = tension['low_strain_after_cut_start' if self.port.closures else 'low_strain']
        check(low <= item['strain'] <= tension['high_strain'], 'transient strain outside band')
        item['phase'] = self.r['phase']
        item['closures'] = self.port.closures
        self.r['tracking'].append(item)

    def aperture(self, angle):
        w = self.w
        for arm in SIDES:
            q = self.grip['arms'][arm]['close_rad'] if angle is None else angle
            check(w.call('setGrip', w.index[arm], q) is True, arm+' aperture refused')
            check(all(abs(w.sim.getJointPosition(w.by[n])-q) < 1e-6 for n in w.arm_cfg[arm]['grip_joints']),
                  'aperture readback')
        w.steps(2)

    def edges_pose(self, fraction, pull=0.):
        w = self.w
        for arm, sign in SIDES.items():
            start = self.grip['approach_mm']
            d = start+fraction*(self.grip['arms'][arm]['depth_mm']-start)
            grip.pose(w, arm, self.edge[arm]+(.001*d-pull)*sign*w.u, self.axis[arm], self.normal)
        w.steps(2)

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
                                  DamageBaseline(self.initial))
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
        self.sample('closed', True, 0)
        self.common = {a: {c['node'] for c in cs} for a, cs in self.contacts().items()}
        before = grip.sheet(w)
        self.phase('preload')
        w.on_step = self.track
        for k in range(1, 5):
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
        overview(w, '01_loaded')

    def solve(self, point, z, x):
        port = self.port
        answer = grip.tool_pose.solve(self.w.args.model.pose, port.q(), port.limits(), point, z, x,
                                      yaw_col=0, tol_p=1e-6, tol_axis=.0001)
        q = answer['q']
        check(answer['converged'] and np.max(np.abs(q[:2])) <= self.spec['shaft_abs_max_deg'],
              f'bounded cutter pose refused {answer}')
        return q

    def move(self, q, closed=True):
        p = self.port
        check(p.safe() and p.closed() == closed, 'motion precondition')
        check(p.move(q), 'guarded cutter motion refused')
        check(p.safe() and p.closed() == closed and np.allclose(p.q(), q, atol=1e-6, rtol=0),
              'cutter motion readback')

    def scissors(self, opening):
        port, w = self.port, self.w
        check(port.safe() and port.closed() == opening and port.closures < 4, 'blade interlock')
        w.armed_verb = .5 if opening else 0.
        try:
            ok = port.set_open() if opening else port.cut()
            check(ok and port.safe(), 'cutter aperture refused')
        finally:
            w.armed_verb = None

    def cut(self):
        w, port = self.w, self.port
        for k, target in enumerate(self.spec['targets']):
            self.phase('align_'+str(target))
            with w.truth.purpose('mechanical_cut_planning'):
                nodes = w.nodes()
            point, z, x = aim(nodes, target, w.args.model, w.u, w.v, self.spec['aim_before_diagonal_mm'])
            if k == 0:
                entry = self.solve(nodes[0, 11:13].mean(0)-self.spec['entry_before_edge_mm']*.001*w.v, z, x)
                self.move(entry)
            start = self.solve(point-.001*self.spec['max_advance_mm'][k]*w.v, z, x)
            self.move(start)
            end = self.solve(point, z, x)
            self.scissors(True)
            self.phase('advance_'+str(target))
            self.move(end, closed=False)
            overview(w, f'{2*k+2:02d}_before_{target}')
            with w.truth.purpose('mechanical_cut_planning'):
                fresh = w.nodes()
            fresh_point, _, _ = aim(fresh, target, w.args.model, w.u, w.v, self.spec['aim_before_diagonal_mm'])
            check(np.linalg.norm(fresh_point-point) < .00005, 'stale target at closure')
            self.r['room_mm'].append(check_sweep(w, fresh, target, point))
            self.phase('cut_'+str(target))
            self.scissors(False)
            edges = self.sample('cut_'+str(target), True, target)
            base.write(w.args.out/f'edges_{target}.json', edges)
            self.phase('review_'+str(target))
            self.move(start)
            self.move(entry)
            overview(w, f'{2*k+3:02d}_after_{target}')
        self.phase('return_ready')
        self.move(port.ready_q)
        check(port.ready() and port.closures == 4, 'return to ready failed')
        self.final = self.sample('ready', True, self.spec['goal_rows'])
        self.r['continuous_ids'] = {a: sorted(ids) for a, ids in self.common.items()}
        overview(w, '10_ready')
        grip.capture(w, w.args.out, 'after_cut')
        w.on_step = None

    def release(self):
        w = self.w
        self.phase('release')
        check(self.port.ready(), 'release requires closed cutter at ready')
        self.aperture(self.grip['open_rad'])
        for k, f in enumerate((None, .75, .5, .25, 0.)):
            if f is not None:
                self.edges_pose(f)
            if f == 0.:
                w.steps(10)
            current = self.sample('release_'+str(k), False, self.spec['goal_rows'])
            check(self.port.ready() and np.array_equal(current, self.final), 'movement or damage on release')
        overview(w, '11_clear')
        self.phase('complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24783)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    a = parser.parse_args()
    check(a.host in ('localhost', '127.0.0.1') and a.port in range(24780, 24784), 'local dedicated port required')
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    a.out = a.out or ROOT/'validation/task/bilateral_cut_v1'/a.run_id
    spec, params = base.load(SPEC), base.load(grip.SPEC)
    check(spec['targets'] == [3, 5, 7, 9] and spec['goal_rows'] == 9 and params['hold_steps'] == 120
          and spec['max_advance_mm'] == [3, 2, 2, 2] and spec['depth_min_mm'] == 2.5
          and spec['transport_min_fraction'] == .8 and spec['shaft_abs_max_deg'] == 3
          and saved['pull_per_arm_m'] == .0002 and cfg['grasp']['min_nodes'] == 3, 'fixture drift')
    a.out.mkdir(parents=True, exist_ok=False)
    print(a.out, flush=True)
    sources = [SPEC, RIM, grip.SPEC, grip.CONTACT, Path(grip.__file__), Path(grip.audit.__file__),
               Path(__file__), Path(terminal.__file__), Path(base.__file__), a.scene,
               ROOT/'src/tissue/tissue.lua', grip.bend.HINGE, ROOT/'scripts/task/seam_damage_v2.py',
               ROOT/'scripts/task/sim_world.py', ROOT/'scripts/task/tool_pose.py']
    r = dict(passed=False, phase='start', protocol=spec, grip=params, pull_m=saved['pull_per_arm_m'],
             hashes={p.name: base.sha256(p) for p in sources}, checkpoints={}, tracking=[], transport_mm={},
             moves=[], room_mm=[])
    base.write(a.out/'protocol.json', r)
    try:
        with grip.lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as record:
            r['dedicated'] = record
            client, sim = base.connect(a)
            try:
                w = CutWorld(client, sim, a, cfg, mode='full')
                w.truth.strict = True
                r['controller_sha256'] = w.controller_sha256
                try:
                    trial = Trial(w, plan, r)
                    trial.load()
                    trial.cut()
                    trial.release()
                finally:
                    w.hold()
                    if w.sheet_origin is not None:
                        with w.truth.purpose('scoring'):
                            base.write(a.out/'final.json', w.call('tissueConstraints'))
                            r['tissue'] = w.truth.tissue_stats()
                        r.update(truth=w.truth.reads_by_purpose, rcm=w.call('getRCMStats'))
            finally:
                base.stop_simulation(client, sim)
        r['passed'] = True
        print('PASS', r['transport_mm'], flush=True)
    except Exception as exc:
        r['error'] = str(exc)
        raise
    finally:
        base.write(a.out/'result.json', r)


if __name__ == '__main__':
    main()
