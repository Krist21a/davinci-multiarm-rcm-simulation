"""Fresh paired ECM-controlled cuts with bilateral contact support in one scene."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np

import run_phase2_optics as optics
import run_bilateral_demo_v2 as demo
from run_phase2_optics import ROOT, base, check, parent as visual, write
from run_bilateral_motion_v2 import Trial, parent, pilot

cut = parent.cut
SPEC = ROOT/'config/task/phase3_bilateral_vision_v1.json'
CONTROL = optics.SPEC.with_name('phase2_visual_control_v1.json')
RESULT = ROOT/'validation/task/phase2_visual_control_v1/summary.json'


def overlay():
    bend = cut.grip.bend
    return ('\nlocal drawPrinted=render\n' + bend.CERT.read_text(encoding='utf8')
            + bend.BANKS.replace('not T.seamMode', 'T.seamMode'))


def digest(nodes, tcp, u, v, steps):
    check(len(nodes) >= steps and len(tcp) >= steps, 'short contact history')
    return sha256(b''.join(np.asarray(a, dtype='<f8').tobytes()
                           for a in (nodes[:steps], tcp[:steps], u, v))).hexdigest()


def registration():
    spec = base.load(SPEC)
    batch = demo.manifest('recovery')
    optical = optics.registration(CONTROL)
    check(base.sha256(optics.MILESTONE) == spec['mechanical_sha256']
          and base.sha256(RESULT) == spec['optical_sha256'] and base.load(RESULT)['qualified']
          and spec['modes'] == ['fixed', 'feedback']
          and list(batch['cases']) == list(spec['preload_sha256']) == ['nominal', 'fresh_h_plus']
          and spec['view'] == 'center_3', 'unregistered paired inputs')
    files = (Path(__file__), SPEC, Path(demo.__file__), Path(pilot.parent.policy.__file__),
             cut.grip.bend.CERT, cut.RIM, cut.grip.CONTACT)
    batch.update(stage='bilateral_vision', joint=spec, optical=optical,
                 joint_sources={p.name: base.sha256(p) for p in files},
                 print_sha256=sha256(overlay().encode()).hexdigest())
    return batch


class JointWorld(cut.CutWorld):
    def start(self):
        check(self.args.variant == 'transverse_hinge_v1'
              and self.controller_sha256 == cut.grip.bend.NATIVE, 'unregistered native scene')
        sim = self.sim
        physics = cut.stage(sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n'))
        self.physics_sha256 = sha256(physics.encode()).hexdigest()
        check(self.physics_sha256 == base.load(pilot.live.tension.PARENT)['controller_sha256'],
              'bilateral physics drift')
        code = physics + overlay()
        sim.setStringProperty(self.ctrl, 'code', code)
        check(sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n') == code, 'staging mismatch')
        self.controller_sha256 = sha256(code.encode()).hexdigest()
        cut.SimWorld.start(self)


class JointTrial(Trial):
    def watch(self):
        # Keep the original compression, contact persistence, slip and strain
        # interlocks. Never call the mechanical cutter or its geometry planner.
        entry = self.observe()
        check(all(h['state'] == 'stable' for h in entry['health'].values()), 'support alarm')
        support = pilot.parent.policy.supports(self.raw[-1][0], entry['contacts'],
                                                self.w.u, self.w.v, self.grip['layer_m'])
        check(all(len(ids) >= 2 for ids in support.values()), 'lost second deep contact')
        pilot.live.tension.TensionTrial.track(self)

    def handoff(self, data):
        w = self.w
        nodes, tcp = zip(*self.raw)
        pin = digest(nodes, tcp, w.u, w.v, 128)
        self.r['preload_sha256'] = pin
        check(len(self.raw) == 128 and pin == self.r['expected_preload'], 'preload differs from Phase 2')
        ready = np.asarray(self.plan['fixture_geometry']['ready_q'])
        check(self.port.ready() and self.port.safe(), 'handoff refused')
        data.update(ready_q=ready.tolist(), uncut_sha256=base.sha256(w.args.out/'uncut.json'),
                    truth_at_handoff=deepcopy(w.truth.reads_by_purpose))
        loaded = {a: np.asarray(w.target_of(a)) for a in cut.SIDES}
        self.port = JointPort(w, w.args, self.plan, data, ready, self.port.baseline, None, loaded)
        self.port.support = self
        self.phase('optical')
        w.on_step = self.watch
        fsm = visual.old.FSM(optics.World(self.port, 9, w.args.model, sigma=0.))
        try:
            fsm.run()
        finally:
            w.on_step = None
            data.update(state=fsm.state, reason=fsm.reason, closures=self.port.closures,
                        closed=self.port.closed(), ready=self.port.ready(), q=self.port.q().tolist(),
                        truth_at_stop=deepcopy(w.truth.reads_by_purpose))
        check(fsm.state == 'DONE', fsm.reason or 'incomplete optical task')
        check(self.port.ready() and self.port.safe(), 'closed return refused')
        self.final = self.sample('ready', True, 9)
        self.release()


class JointPort(visual.Port):
    def verb(self, value):
        check(self.closures < 4, 'bilateral closure budget')
        return super().verb(value)

    def recover(self, state):
        raise ValueError('support recovery disabled in paired screen: '+state)

    def at_review(self, bites):
        super().at_review(bites)
        trial = self.support
        trial.entry = np.asarray(self.report['entrance_q'])
        # The suffix indexes the original four control windows. It is never
        # passed to the optical reader as a measurement or a target.
        trial.phase('review_'+str(trial.spec['targets'][bites-1]))
        trial.parked()
        self._fixed_view('review')
        check(trial.tick == 25, 'missing ECM review transition')
        self.w.steps(5)
        check(trial.tick == 30 and self.stationary(), 'interrupted review')
        trial.sample('hold_'+str(bites), True)
        self.loaded = {a: np.asarray(self.w.target_of(a)) for a in cut.SIDES}
        trial.phase('optical')


def episode(w, plan, r, data):
    trial = JointTrial(w, plan, r)
    r.update(physics_sha256=w.physics_sha256, controller_sha256=w.controller_sha256)
    try:
        trial.load()
        trial.handoff(data)
        check(r['phase'] == 'complete', 'incomplete release')
        r.update(outcome='completed', passed=True)
    except ValueError as exc:
        r.update(outcome='rejected', error=str(exc), traceback=traceback.format_exc())
    finally:
        w.on_step = None
        w.hold()
        for name, frames in (('setup', trial.extra), ('support', trial.raw)):
            if frames:
                path = w.args.out/(name+'.npz')
                nodes, tcp = zip(*frames)
                with path.open('xb') as f:
                    np.savez_compressed(f, nodes=nodes, tcp=tcp, u=w.u, v=w.v, rest=w.cutline_rest_m)
                r[name+'_sha256'] = base.sha256(path)
        if w.sheet_origin is not None:
            with w.truth.purpose('scoring'):
                write(w.args.out/'final.json', w.call('tissueConstraints'))
                r['tissue'] = w.truth.tissue_stats()
            r.update(truth=w.truth.reads_by_purpose, rcm=w.call('getRCMStats'),
                     final_sha256=base.sha256(w.args.out/'final.json'))


def worker(port, jobs):
    results = {}
    for a, plan, cfg, r in jobs:
        a.port = port
        batch = base.load(a.out.parent/'registration.json')
        spec = batch['joint']
        view = batch['optical']['plan']['cases'][spec['view']]
        plan['views']['ecm_work'][0] = view['work_yaw_deg']
        r.update(mode=batch['mode'], expected_preload=spec['preload_sha256'][a.challenge])
        data = dict(case='nominal', slot=a.challenge, input=view, mode='control',
                    registration_sha256=r['batch_sha256'], trace=[], moves=[], captures={},
                    receipts={}, scoring_sidecars={}, review_sidecars={}, clearances=[], event={})
        print('Starting', r['mode'], a.challenge, port, flush=True)
        try:
            (a.out/'scoring').mkdir()
            with TemporaryDirectory(dir=a.stage_dir, prefix='joint_') as tmp:
                a.stage_dir = Path(tmp)
                with optics.lane.dedicated(a.launch_simulator, port, a.out/'simulator.log') as instance:
                    r['dedicated'] = instance
                    client, sim = base.connect(a)
                    try:
                        w = JointWorld(client, sim, a, cfg, mode='full')
                        w.truth.strict = True
                        episode(w, plan, r, data)
                    finally:
                        base.stop_simulation(client, sim)
        except Exception as exc:
            r.update(outcome='infrastructure_error', passed=False, error=str(exc), traceback=traceback.format_exc())
        finally:
            write(a.out/'run.json', data)
            r['run_sha256'] = base.sha256(a.out/'run.json')
            write(a.out/'result.json', r)
        results[a.challenge] = r['outcome']
        print('Finished', a.challenge, r['outcome'], r.get('error', ''), flush=True)
    return results


def main():
    args = pilot.parser().parse_args()
    batch = registration()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    write(root/'registration.json', batch)
    for mode in batch['joint']['modes']:
        args.out = root/mode
        pilot.collect(args, dict(batch, mode=mode), worker)


if __name__ == '__main__':
    main()
