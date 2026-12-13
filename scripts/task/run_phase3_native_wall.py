"""Native ECM observations of four prescribed defect states on held-out bilateral coupons."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase3_marker_first_cut as cut
from run_phase3_marker_first_cut import ROOT, base, check, live, optics, pilot, trial
import phase3_wall_screen_v2 as split

first = live.first
SPEC = ROOT/'config/task/phase3_native_wall_v1.json'
FIXTURE = ROOT/'src/tissue/phase3_native_wall_fixture_v1.lua'
WALL = ROOT/'validation/task/phase3_wall_screen_v2'
VERIFIER = ROOT/'scripts/analysis/verify_phase3_native_wall.py'
PLAIN = first.overlay


def overlay():
    return PLAIN()+'\n'+live.third.renderer()+'\n'+FIXTURE.read_text(encoding='ascii')


def registration():
    spec = base.load(SPEC)
    reader = base.load(optics.verify(WALL/'registration.json', spec['reader_registration_sha256']))
    last = base.load(optics.verify(WALL/'summary.json', spec['reader_screen_sha256']))
    check(split.registration() == reader and last['registration_sha256'] == spec['reader_registration_sha256']
          and not last['controller_authorized'] and not last['passed'], 'frozen wall inputs changed')
    preview = base.load(optics.verify(cut.PRIOR, spec['preview_sha256']))
    prior = base.load(optics.verify(first.demo.RESULT, spec['demo_sha256']))
    batch = first.demo.manifest('milestone')
    check(optics.digest(batch) == spec['demo_manifest_sha256'] and prior['milestone_verified']
          and spec['masks'] == [0, 31, 63, 127], 'unexpected milestone or control list')
    names = [k for k in batch['cases'] if k not in ('nominal', 'fresh_h_plus', 'fresh_h_minus')]
    check(names == list(spec['preloads']) and len(set(spec['preloads'].values())) == 5,
          'wrong shape schedule')
    slots = {f'{name}_{mask:03d}': dict(source=name, mask=mask)
             for name in names for mask in spec['masks']}
    for key in ('cases', 'offsets', 'placements'):
        batch[key] = {name: batch[key][item['source']] for name, item in slots.items()}
    pins = {k: spec['preloads'][v['source']] for k, v in slots.items()}
    files = [SPEC, FIXTURE, Path(__file__), VERIFIER, Path(first.__file__), Path(pilot.__file__),
             base.BASE, Path(pilot.live.monitor.__file__), Path(pilot.parent.policy.__file__),
             Path(live.third.__file__), Path(trial.__file__), live.third.FACE, live.third.second.RIM,
             first.cut.RIM, first.cut.grip.bend.CERT, first.cut.grip.CONTACT]
    batch.update(stage=spec['id'], native=spec, slots=slots, mode='fixed', center_m=preview['center_m'],
                 joint=dict(view='center_3', preload_sha256=pins),
                 optical=dict(plan=dict(cases=dict(center_3=dict(work_yaw_deg=3, first_mm=3)))),
                 overlay_sha256=sha256(overlay().encode()).hexdigest(),
                 native_sources={p.resolve().relative_to(ROOT).as_posix(): base.sha256(p) for p in files})
    return batch


def check_table(edges, mask):
    """Match every live bit by material identity, independent of spring iteration order."""
    keys = split.screen.seam_damage_v2.KEYS
    table = np.asarray(edges)
    check(table.dtype.kind in 'iu' and table.size == 3*len(keys), 'invalid control table')
    table = table.reshape(-1, 3)
    pairs = np.sort(table[:, :2], axis=1)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    check(np.array_equal(pairs[order], keys) and np.isin(table[:, 2], [0, 1]).all(), 'bond identity')
    lost = [tuple(k) for k in keys[table[order, 2] == 0]]
    targets = [(k, k+d) for k in (11, 35, 59) for d in (1, 25)]+[(83, 84)]
    check(mask in (0, 31, 63, 127) and lost == [k for j, k in enumerate(targets) if mask & (1 << j)],
          'unexpected control defects')
    return len(lost)


def exposure(w, port, folder):
    sim, cam = w.sim, w.cam
    param = sim.visionfloatparam_perspective_angle
    old_size = list(sim.getVisionSensorRes(cam))
    angle = sim.getObjectFloatParam(cam, param)
    stamp, q = sim.getSimulationTime(), port.q().copy()
    pose, view = np.column_stack(w.camera()), w.target_of(w.view)
    limits = w.call('tissueConstraints')
    try:
        sim.setObjectFloatParam(cam, param, float(np.deg2rad(20)))
        sim.setIntArray2Property(cam, 'resolution', [2560, 1920])
        check(w.call('drawTemporalMaterial') is True, 'native print failed')
        sim.handleVisionSensor(cam)
        rgb, a = sim.getVisionSensorImg(cam)
        raw, b = sim.getVisionSensorDepth(cam, 1)
        check(list(a) == list(b) == [2560, 1920] and
              abs(sim.getObjectFloatParam(cam, param)-np.deg2rad(20)) < 1e-6, 'incorrect optics')
    finally:
        sim.setObjectFloatParam(cam, param, angle)
        sim.setIntArray2Property(cam, 'resolution', old_size)
        check(w.call('setCellCertificatePrint', False) is True, 'restore print failed')
    check(np.array_equal(pose, np.column_stack(w.camera())) and np.array_equal(q, port.q())
          and np.array_equal(view, w.target_of(w.view)) and stamp == sim.getSimulationTime()
          and np.array_equal(limits, w.call('tissueConstraints')) and port.ready() and port.safe()
          and list(sim.getVisionSensorRes(cam)) == old_size
          and abs(sim.getObjectFloatParam(cam, param)-angle) < 1e-6, 'exposure changed state')
    path = folder/'native_review.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, rgb=np.frombuffer(bytes(rgb), np.uint8).reshape(1920, 2560, 3)[::-1],
                            depth=np.frombuffer(bytes(raw), '<f4').reshape(1920, 2560)[::-1],
                            cam_R=pose[:, :3], cam_t=pose[:, 3], far=w.far, q=q, stamp=stamp,
                            focal=1280/np.tan(np.deg2rad(10)), ecm=view)
    return dict(sha256=base.sha256(path), time_s=stamp, pose=pose.tolist(), q=q.tolist(), view=view)


class ControlTrial(first.JointTrial):
    def handoff(self, data):
        w, port = self.w, self.port
        batch = base.load(w.args.out.parent/'registration.json')
        slot = batch['slots'][w.args.challenge]
        nodes, tcp = zip(*self.raw)
        pin = first.digest(nodes, tcp, w.u, w.v, 128)
        data.update(mode='native_control', control=slot, preload_sha256=pin,
                    uncut_sha256=base.sha256(w.args.out/'uncut.json'))
        check(len(self.raw) == 128 and pin == self.r['expected_preload'] and not port.closures
              and port.ready() and port.safe(), 'unqualified preload')
        check_table(w.call('tissueConstraints'), 0)
        data['ready_q'] = port.q().tolist()
        self.phase('native_control')
        w.on_step = self.watch
        mask = slot['mask']
        n = w.call('prepareWallControl', mask)
        table = w.call('tissueConstraints')
        check(n == check_table(table, mask), 'fixture initialization failed')
        base.write(w.args.out/'initialized.json', table)
        data['initialized_sha256'] = base.sha256(w.args.out/'initialized.json')
        check(w.command(w.view, *batch['native']['review'], 25), 'review pose refused')
        w.steps(5)
        check(len(self.raw) == 158 and self.tick == 30 and port.ready() and port.safe()
              and not port.closures and np.array_equal(table, w.call('tissueConstraints')),
              'unstable review')
        data['image'] = exposure(w, port, w.args.out)
        data['closures'] = port.closures
        self.phase('complete')  # acquisition only, no task or release claim


def worker(port, jobs):
    with trial.calibration(base.load(jobs[0][0].out.parent/'registration.json')['center_m']), \
            patch.object(first, 'overlay', overlay), patch.object(first, 'JointTrial', ControlTrial):
        return first.worker(port, jobs)


if __name__ == '__main__':
    args = pilot.parser().parse_args()
    pilot.collect(args, registration(), worker)
