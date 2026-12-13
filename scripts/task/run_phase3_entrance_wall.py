"""Native partial and overrun controls with the closed PSM2 at the actual optical entrance."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run_phase3_shadow_cut as shadow
from run_phase3_shadow_cut import ROOT, base, check, live, optics, pilot, trial
import run_phase3_native_wall as fixture
import verify_phase3_shadow_cut as shadow_audit

first = live.first
SPEC = ROOT/'config/task/phase3_entrance_wall_v1.json'
SHADOW = ROOT/'validation/task/phase3_shadow_cut_v1/summary.json'
VERIFIER = ROOT/'scripts/analysis/verify_phase3_entrance_wall.py'


def registration():
    spec = base.load(SPEC)
    prior = base.load(optics.verify(SHADOW, spec['shadow_sha256']))
    cut_batch, refs = shadow.registration()
    check(prior['registration_sha256'] == optics.digest(cut_batch) and prior['shadow_passed']
          and all(prior[k] == v for k, v in shadow_audit.totals(prior['cases']).items())
          and prior['shadow_verified'] == 5 and not prior['controller_authorized'], 'shadow drift')
    batch = fixture.registration()
    inputs = {r['name']: {k: r['frames'][k] for k in ('001_work', '002_review')} for r in refs}
    check(list(inputs) == list(batch['native']['preloads']) and spec['masks'] == [31, 63, 127]
          and list(spec['views']) == ['across', 'tip', 'away'], 'wrong control schedule')
    names = [n for n, s in batch['slots'].items() if s['mask'] in spec['masks']]
    for k in ('cases', 'placements', 'offsets', 'slots'):
        batch[k] = {n: batch[k][n] for n in names}
    files = (SPEC, SHADOW, Path(__file__), VERIFIER, Path(fixture.__file__), Path(shadow.__file__),
             Path(live.__file__), Path(first.__file__), Path(shadow.native.__file__),
             Path(shadow.native.split.__file__), Path(shadow.native.split.reader.__file__))
    batch.update(stage=spec['id'], entrance=spec, expected=inputs,
                 entrance_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files})
    return batch


def camera_vertices(vertices, spec, view):
    """Rigidly place a disposable copy in the sensor frame. No scaling or optical feedback."""
    center = vertices.mean(axis=0)
    local = vertices-center
    axes = np.linalg.svd(local, full_matrices=False)[2].T
    longitudinal = local@axes[:, 0]
    span = np.ptp(longitudinal)
    if np.sum(longitudinal < longitudinal.min()+span/5) > np.sum(longitudinal > longitudinal.max()-span/5):
        axes[:, 0] *= -1
    # Choose a deterministic roll from the dominant component in object coordinates.
    if axes[np.argmax(abs(axes[:, 1])), 1] < 0:
        axes[:, 1] *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    p = local@axes
    anchor = (p.max(0)+p.min(0))/2
    if view == 'tip':
        anchor[0] = p[:, 0].min()+.001
        band = p[np.abs(p[:, 0]-anchor[0]) <= .0005, 1:]
        check(len(band) >= 3, 'missing tip section')
        anchor[1:] = (band.min(0)+band.max(0))/2
    uv = np.array(spec['views'][view])
    distance = spec['distance_m']
    focal = 1280/np.tan(np.deg2rad(10))
    target = np.r_[(np.array([1279.5, 959.5])-uv)*distance/focal, distance]
    check(.01 < span < .02 and np.linalg.det(axes) > .999999, 'unexpected mesh scale or rotation')
    return p-anchor+target


@contextmanager
def foreground(w, spec, view, vertices, faces):
    s = w.sim
    xyz = camera_vertices(vertices, spec, view)
    R, t = w.camera()
    handle = s.createMeshShape(0, 0., (xyz@R.T+t).ravel().tolist(), faces)
    try:
        s.setObjectInt32Param(handle, s.shapeintparam_static, 1)
        s.setObjectInt32Param(handle, s.shapeintparam_respondable, 0)
        s.setShapeColor(handle, None, s.colorcomponent_ambient_diffuse, [0., 0., 0.])
        s.setShapeColor(handle, None, s.colorcomponent_specular, [0., 0., 0.])
        s.setShapeColor(handle, None, s.colorcomponent_emission, [.42, .46, .50])
        check(s.getObjectInt32Param(handle, s.shapeintparam_static) == 1 and
              s.getObjectInt32Param(handle, s.shapeintparam_respondable) == 0, 'active replica')
        yield
    finally:
        s.removeObjects([handle])


def capture_series(w, port, spec):
    # The current reference is the closed entrance, not the distant task-ready pose.
    target = SimpleNamespace(q=port.q, ready=port.stationary, safe=port.safe)
    src = w.by[spec['mesh']]
    points, faces, *_ = w.sim.getShapeMesh(src)
    vertices = np.asarray(points).reshape(-1, 3)
    mesh = w.args.out/'passive_source.npz'
    with mesh.open('xb') as stream:
        np.savez_compressed(stream, vertices=vertices, faces=np.asarray(faces))
    images = {}
    for key in ['clear', *spec['views'], 'restored']:
        folder = w.args.out/key
        folder.mkdir()
        if key in spec['views']:
            with foreground(w, spec, key, vertices, faces):
                images[key] = fixture.exposure(w, target, folder)
        else:
            images[key] = fixture.exposure(w, target, folder)
    return images, base.sha256(mesh)


class AtEntrance(Exception):
    """Switch to the stationary acquisition after an intact preflight."""


class EntrancePort(live.Port):
    def move(self, q):
        check(not self.report['moves'] and self.closed() and self.ready(), 'only initial alignment allowed')
        return super().move(q)

    def verb(self, value):
        raise ValueError('cutter verbs disabled during entrance controls')

    def log_receipt(self, prior, val, n):
        super().log_receipt(prior, val, n)
        check((prior, val, n) == (None, 'UNCUT', 0) and not self.alt and self.stationary(),
              'intact entrance required')
        raise AtEntrance()


class EntranceTrial(live.Trial):
    def handoff(self, data):
        try:
            super().handoff(data)
        except AtEntrance:
            self.collect(data)
        else:
            raise ValueError('missed intact entrance')

    def collect(self, data):
        w, port = self.w, self.port
        batch = base.load(w.args.out.parent/'registration.json')
        slot = batch['slots'][w.args.challenge]
        frames = {k: m['sha256'] for k, m in data['captures'].items()}
        check(frames == batch['expected'][slot['source']] and len(self.raw) == 168
              and not port.closures and port.stationary() and port.safe(), 'different optical entrance')
        data.update(control=slot, entrance_time=w.sim.getSimulationTime())
        self.phase('entrance_control')
        w.on_step = self.watch
        w.steps(58)
        check(len(self.raw) == 226 and port.stationary() and port.safe(), 'unstable before fixture')
        fixture.check_table(w.call('tissueConstraints'), 0)
        count = w.call('prepareWallControl', slot['mask'])
        initial = w.call('tissueConstraints')
        check(count == fixture.check_table(initial, slot['mask']), 'incorrect defect')
        path = w.args.out/'initialized.json'
        base.write(path, initial)
        data.update(initialized_sha256=base.sha256(path), defect_time=w.sim.getSimulationTime())
        w.steps(68)
        check(len(self.raw) == 294 and port.stationary() and port.safe() and not port.closures
              and initial == w.call('tissueConstraints'), 'unstable hold')
        data['images'], data['mesh_sha256'] = capture_series(w, port, batch['entrance'])
        check(initial == w.call('tissueConstraints') and port.stationary(), 'exposure changed hold')
        self.phase('complete')


def worker(port, jobs):
    batch = base.load(jobs[0][0].out.parent/'registration.json')
    check(batch == registration(), 'registration changed')
    with trial.calibration(batch['center_m']), patch.object(first, 'overlay', fixture.overlay), \
            patch.object(live, 'Port', EntrancePort), patch.object(first, 'JointTrial', EntranceTrial):
        return first.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
