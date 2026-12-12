"""Uncut bilateral grasp demonstration in a disposable simulator instance."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task', 'vision', 'analysis', 'build', 'learn')]
import marked_hinge_sim_lane as lane
import run_m5_v4_bend_pair_v1 as bend
import tool_pose
import bilateral_grip_audit as audit
from sim_world import SimWorld

base = bend.base
check = base.check
SPEC = ROOT/'config/task/bilateral_grip_v1.json'
CONTACT = ROOT/'src/tissue/bilateral_contact_v1.lua'
SIDES = {'psm1': 1, 'psm3': -1}
FACES = ('yaw_ref1_respondable_visual', 'yaw_ref2_respondable_visual')


def replace_once(source, key, value):
    if source.count(key) != 1:
        raise ValueError('unexpected solver anchor: '+key)
    return source.replace(key, value)


def stage(source):
    """Replace only the legacy grasper constraints in a stopped staging copy."""
    start, end = 'function tissueGrasp(index)', 'local function tissueStep()'
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError('unexpected tissue solver')
    source = source[:source.index(start)] + CONTACT.read_text(encoding='ascii') + '\n' + source[source.index(end):]
    source = replace_once(source, 'local function render()',
                          'local expandLayer,resetContacts\nlocal function render()')
    source = replace_once(source, '    if #T.shapes>0 then sim.removeObjects(T.shapes) end',
                          '    expandLayer(verts,indices)\n    if #T.shapes>0 then sim.removeObjects(T.shapes) end')
    source = replace_once(source, 'T=nil;cutArmed={}', 'resetContacts();T=nil;cutArmed={}')
    source = replace_once(source,
        'for i,arm in ipairs(arms) do if not jawsClosed(arm) then tissueRelease(i) end end',
        'contactBegin()')
    source = replace_once(source,
        'if p.arm then T.x[k]=sim.multiplyVector(sim.getObjectMatrix(arms[p.arm].tcp,sim.handle_world),p.rel) else T.x[k]=v3(p.fixed) end',
        'assert(p.fixed and not p.arm);T.x[k]=v3(p.fixed)')
    source = replace_once(source, '    end\n    local m=0\n    for _,s in ipairs(T.springs) do',
        '        contactProject()\n    end\n    contactEnd()\n    local m=0\n    for _,s in ipairs(T.springs) do')
    source = replace_once(source,
        'for _,p in pairs(T.pinned) do if p.arm then local a=arms[p.arm].arm;grasped[a]=(grasped[a] or 0)+1 end end',
        'grasped=contactStats()')
    source = replace_once(source, 'if not jawsClosed(arm) then tissueRelease(index) end',
                          'if math.abs(after-before)>1e-9 then invalidateAperture(index) end')
    return bend.stage(source)


class ContactWorld(bend.Coupon):
    def start(self):
        check(self.controller_sha256 == bend.NATIVE, 'controller drift')
        sim = self.sim
        source = stage(sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n'))
        sim.setStringProperty(self.ctrl, 'code', source)
        check(sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n') == source, 'stage mismatch')
        self.controller_sha256 = hashlib.sha256(source.encode()).hexdigest()
        SimWorld.start(self)


def matrix(w, name):
    return np.array(w.sim.getObjectMatrix(w.by[name], -1)).reshape(3, 4)


def sheet(w):
    with w.truth.purpose('scoring'):
        return w.nodes().reshape(-1, 3)


def pose(w, arm, target, z, normal):
    q, state = w._tool_q(arm)
    fk = w._tool_fk(arm)
    solution = tool_pose.solve(fk, q, w._tool_limits(arm, state), target, z, np.cross(normal, z),
                               yaw_col=0, iters=25, tol_p=2e-6, tol_axis=.001)
    q = solution['q']
    m = fk(q)
    check(np.linalg.norm(target-m[:, 3]) < 1e-5 and m[:, 1]@normal > .9999 and m[:, 2]@z > .9999,
          f'{arm} unreachable pose {solution}')
    check(w.tool_command(arm, q, n=0), arm+' motion refused')


def hide_tcp(w, arm):
    s = w.sim
    h = w.by[arm+'_tool_tip_visual']
    flags = s.getObjectSpecialProperty(h) & ~s.objectspecialproperty_renderable
    s.setObjectInt32Param(h, s.objintparam_visibility_layer, 0)
    s.setObjectSpecialProperty(h, flags)
    check(s.getObjectSpecialProperty(h) == flags, 'marker flags changed')


def audit_patch(w, arm, contacts, spec, path):
    data = dict(nodes=sheet(w), tcp=matrix(w, arm+'_tcp'), u=w.u, v=w.v)
    meshes = []
    for part in FACES:
        name = arm+'_'+part
        v, f, *_ = w.sim.getShapeMesh(w.by[name])
        m = matrix(w, name)
        data[part] = np.array(v).reshape(-1, 3)@m[:, :3].T + m[:, 3]
        data[part+'_faces'] = np.array(f, dtype=int).reshape(-1, 3)
        meshes.append((data[part], data[part+'_faces']))
    np.savez_compressed(path, **data)
    result = audit.verify(data['nodes'], data['tcp'], *meshes, contacts, spec['layer_m'],
                          w.cfg['grasp']['min_nodes'])
    sign = SIDES[arm]
    edge = data['nodes'].reshape(14, 24, 3)[:, 0 if sign == 1 else -1]
    support = data['nodes'][[c['node'] for c in contacts]]
    depths = audit.edge_depths(edge, np.vstack([data['tcp'][:, 3], support]), sign*w.u, w.v)
    result.update(tcp_depth_mm=float(depths[0]), deepest_contact_mm=float(depths[1:].max()))
    return result


def capture(w, out, phase):
    """Native side views. Sensor creation and rendering never advance physics."""
    s = w.sim
    t, before = s.getSimulationTime(), sheet(w)
    aux = s.createVisionSensor(1+2+4+128, [960, 720, 0, 0],
        [.011, .09, float(np.deg2rad(34)), .001, 0, 0, .1, .12, .15, 0, 0])
    try:
        for arm in SIDES:
            m = matrix(w, arm+'_tcp')
            for view, side, tilt in [('side', 1, 0.), ('reverse', -1, 0.), ('edge', -1, .32)]:
                z = -side*m[:, 0] - tilt*m[:, 1]
                z /= np.linalg.norm(z)
                x = np.cross(-m[:, 2], z)
                y = np.cross(z, x)
                point = m[:, 3] - .0015*m[:, 2]
                cam = np.column_stack([x, y, z, point-.017*z])
                s.setObjectMatrix(aux, -1, cam.ravel().tolist())
                s.handleVisionSensor(aux)
                rgb, res = s.getVisionSensorImg(aux)
                frame = np.frombuffer(bytes(rgb), np.uint8).reshape(res[1], res[0], 3)[::-1]
                Image.fromarray(frame).save(out/f'{arm}_{phase}_{view}.png')
    finally:
        s.removeObjects([aux])
    check(s.getSimulationTime() == t and np.array_equal(before, sheet(w)), 'render changed physics')


def episode(w, a, plan, saved, spec, report):
    check(w.check_roles()[0] and w.call('homeRCM') is True, 'role/home refused')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:
        check(w.call('setRCMTarget', w.index[w.cutter], *q) is True, 'ready refused')
    w.steps(30)
    check(w.command(w.view, *plan['views']['ecm_work'], 25) and w.jaws_closed(), 'initial pose')
    ready = np.asarray(plan['fixture_geometry']['ready_q'])
    base.place_sheet(w, plan['fixture_geometry'])
    with w.truth.purpose('safety_monitor'):
        initial = w.call('tissueConstraints')
    port = base.LivePort(w, a, plan, dict(captures={}), 9, ready, base.DamageBaseline(initial))
    with w.truth.purpose('retractor_planning'):
        nodes = w.nodes().copy()
    normal = np.cross(w.u, w.v)
    edge, axis = {}, {}
    for arm, sign in SIDES.items():
        hide_tcp(w, arm)
        p = spec['arms'][arm]
        c = np.deg2rad(p['angle_deg'])
        axis[arm] = sign*w.u*np.cos(c)+w.v*np.sin(c)
        edge[arm] = nodes[6:8, 0 if sign == 1 else -1].mean(0)+.001*(p['shift_mm']*w.v-.05*normal)

    def aperture(angle):
        for arm in SIDES:
            q = spec['arms'][arm]['close_rad'] if angle is None else angle
            check(w.call('setGrip', w.index[arm], q) is True, arm+' aperture refused')
            check(all(abs(w.sim.getJointPosition(w.by[name])-q) < 1e-6
                      for name in w.arm_cfg[arm]['grip_joints']), arm+' aperture readback failed')
        w.steps(2)

    def move(fraction, load=0.):
        for arm, sign in SIDES.items():
            start = spec['approach_mm']
            depth = start+fraction*(spec['arms'][arm]['depth_mm']-start)
            pose(w, arm, edge[arm]+(.001*depth-load)*sign*w.u, axis[arm], normal)
        for _ in range(2):
            w.steps(1)
            if load:
                monitor()

    def monitor():
        ids = {}
        for arm in SIDES:
            contacts = w.call('getBilateralContacts', w.index[arm])
            ids[arm] = [c['node'] for c in contacts]
            common[arm].intersection_update(ids[arm])
            check(len(common[arm]) >= w.cfg['grasp']['min_nodes'], arm+' lost continuous support')
        report['tracking'].append(ids)

    def sample(phase, holding):
        with w.truth.purpose('safety_monitor'):
            stats = w.truth.tissue_stats()
            intact = bool(np.array_equal(initial, w.call('tissueConstraints')))
        with w.truth.purpose('tension_until_m6'):
            strain = w.cut_line_tension()
        rcm = w.call('getRCMStats')
        contacts = {arm: w.call('getBilateralContacts', w.index[arm]) for arm in SIDES}
        counts = {arm: len(items) for arm, items in contacts.items()}
        report['samples'][phase] = dict(contacts=contacts, counts=counts, strain=strain, intact=intact,
            torn=stats['torn'], cut=stats['cut'], seam_releases=stats['seam_releases'], rcm=rcm)
        print(phase, counts, 'strain', round(strain, 6), flush=True)
        check(port.ready() and intact and stats['cut'] == stats['torn'] == stats['seam_releases'] == 0,
              'fixture damage or cutter motion')
        check(all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005 for s in rcm),
              'RCM or collision fault')
        check(all(count >= w.cfg['grasp']['min_nodes'] if holding else count == 0
                  for count in counts.values()), phase+' contact gate')
        if phase in ('closed', 'loaded', 'hold'):
            report['samples'][phase]['audit'] = {
                arm: audit_patch(w, arm, contacts[arm], spec, a.out/f'{arm}_{phase}.npz') for arm in SIDES}
        return contacts

    aperture(spec['open_rad'])
    move(0)
    for arm in SIDES:
        handles = [w.by[arm+'_'+name] for name in FACES]
        check(w.call('configureContact', w.index[arm], *handles, spec['layer_m'], spec['friction']) is True,
              'grasp configuration refused')
    w.steps(2)
    sample('outside', False)
    for fraction in (.25, .5, .75, 1.):
        move(fraction)
    sample('open', False)
    capture(w, a.out, 'open')
    for angle in (.035, .020, .016, None):
        aperture(angle)
    closed = sample('closed', True)
    capture(w, a.out, 'closed')
    before = sheet(w)
    common = {arm: {c['node'] for c in closed[arm]} for arm in SIDES}
    for k in range(1, 5):
        move(1., k*saved['pull_per_arm_m']/4)
        sample('pull'+str(k), True)
    for k in range(1, spec['hold_steps']+1):
        w.steps(1)
        monitor()
        if k == 30:
            sample('loaded', True)
            check(port.safe(), 'loaded safety gate')
    sample('hold', True)
    after = sheet(w)
    capture(w, a.out, 'loaded')
    for arm, sign in SIDES.items():
        ids = sorted(common[arm])
        report['samples']['hold']['audit'][arm]['continuous_ids'] = ids
        check(len(ids) >= w.cfg['grasp']['min_nodes'], 'lost original contact patch')
        transport = float(np.median((after[ids]-before[ids])@(-sign*w.u))*1000)
        report['transport_mm'][arm] = transport
        check(transport >= .8*saved['pull_per_arm_m']*1000, arm+' excessive slip')
    check(port.safe() and port.ready(), 'loaded safety gate')
    aperture(spec['open_rad'])
    sample('released', False)
    capture(w, a.out, 'released')
    for fraction in (.75, .5, .25, 0.):
        move(fraction)
        sample('withdraw'+str(fraction), False)
    w.steps(10)
    sample('clear', False)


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
    a.out = a.out or ROOT/'validation/task/bilateral_grip_v1'/a.run_id
    a.out.mkdir(parents=True, exist_ok=False)
    print(a.out, flush=True)
    spec = base.load(SPEC)
    check(spec['hold_steps'] >= 120 and saved['pull_per_arm_m'] == .0002, 'unexpected load protocol')
    report = dict(passed=False, samples={}, tracking=[], transport_mm={}, spec=spec, pull_m=saved['pull_per_arm_m'],
                  hashes={p.name: base.sha256(p) for p in (SPEC, CONTACT, Path(__file__), Path(audit.__file__), a.scene)})
    (a.out/'protocol.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    try:
        with lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as record:
            report['dedicated'] = record
            client, sim = base.connect(a)
            try:
                w = ContactWorld(client, sim, a, cfg, mode='full')
                w.truth.strict = True
                report['controller_sha256'] = w.controller_sha256
                try:
                    episode(w, a, plan, saved, spec, report)
                finally:
                    w.hold()
            finally:
                base.stop_simulation(client, sim)
        report['passed'] = True
        print('PASS', report['transport_mm'], flush=True)
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        (a.out/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
