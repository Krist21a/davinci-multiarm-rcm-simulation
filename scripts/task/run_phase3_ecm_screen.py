"""Collect passive ECM viewpoints before and after the guarded midpoint advance. No closure."""
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import run_phase3_first_closure as live
from run_phase3_first_closure import ROOT, base, check, optics, pilot

SPEC = ROOT/'config/task/phase3_ecm_screen_v1.json'
PRIOR = ROOT/'validation/task/phase3_first_closure_v1/summary.json'
RIG = ROOT/'config/instruments/rcm_config.json'
PLAN = ROOT/'config/endoscope/ecm_plan.json'
STAGES = {'004_work': 'closed', '005_work': 'open'}


def rig():
    return next(a for a in base.load(RIG) if a['arm'] == 'ecm')


def pose(target, arm, home):
    yaw, pitch, insertion = target
    lim = arm['limits']
    check(arm['constrain_roll'] and abs(yaw) <= lim['yaw_deg'] and abs(pitch) <= lim['pitch_deg']
          and lim['insertion_min'] <= insertion <= lim['insertion_max'], 'outside ECM envelope')
    axis = np.asarray(arm['axis_home'])
    basis = np.array([arm['transverse_x'], arm['transverse_y']])
    direction = axis+np.tan(np.deg2rad([yaw, pitch]))@basis
    direction /= np.linalg.norm(direction)
    rotation = Rotation.align_vectors(direction, axis)[0].as_matrix()@home
    position = arm['rcm_world']-direction*(arm['rcm_distance_home']-insertion+arm['insertion_home'])
    return np.column_stack((rotation, position))


def registration():
    batch, spec = live.registration(), base.load(SPEC)
    previous = base.load(optics.verify(PRIOR, spec['pilot_sha256']))
    check(base.sha256(RIG) == spec['rig_sha256'] and previous['registration_sha256'] == optics.digest(batch)
          and previous['verified'] == 0 and all(not r['closures'] for r in previous['cases']),
          'first pilot or camera registration changed')
    arm = rig()
    home = np.asarray(base.load(PLAN)['camera_frame_world'])
    views = [spec['reference']]+[list(v) for v in product(spec['yaw_deg'], spec['pitch_deg'], spec['insertion_m'])]
    check(len(set(map(tuple, views))) == len(views) == 28, 'incomplete view set')
    poses = [dict(target=t, matrix=pose(t, arm, home).tolist()) for t in views]
    files = (Path(__file__), SPEC, PLAN, RIG, PRIOR, ROOT/'scripts/analysis/verify_phase3_first_closure.py')
    batch.update(stage=spec['id'], screen=spec, poses=poses, screen_pins={p.name: base.sha256(p) for p in files})
    return batch


def record_meshes(w, out):
    """Save visible instrument geometry for post-stop attribution only."""
    s = w.sim
    meshes = {}
    for name, handle in w.by.items():
        if (not name.startswith(('psm1_', 'psm2_', 'psm3_')) or not name.endswith('_visual')
                or s.getObjectType(handle) != s.object_shape_type
                or not s.getObjectInt32Param(handle, s.objintparam_visibility_layer)):
            continue
        vertices, faces, *_ = s.getShapeMesh(handle)
        matrix = np.asarray(s.getObjectMatrix(handle, -1)).reshape(3, 4)
        meshes[name] = np.reshape(vertices, (-1, 3))@matrix[:, :3].T+matrix[:, 3]
        meshes[name+'_tri'] = np.reshape(faces, (-1, 3)).astype(np.int32)
    check(meshes, 'no instrument meshes')
    with out.open('xb') as f:
        np.savez_compressed(f, **meshes)
    return base.sha256(out)


def expose(port, stage):
    w, s, folder = port.w, port.w.sim, port.optics.a.out
    plan = base.load(folder.parent/'registration.json')
    poses = plan['poses']
    path = folder/stage
    path.mkdir()
    stamp = s.getSimulationTime()
    original = np.column_stack(w.camera())
    joints = port.q().copy()
    check(np.allclose(original, poses[0]['matrix'], atol=1.e-7, rtol=0)
          and port.closed() == (stage == 'closed'), 'wrong source exposure')
    report = dict(time_s=stamp, primary=original.tolist(), q=joints.tolist(), frames=[])
    port.report.setdefault('passive', {})[stage] = report
    copy = s.copyPasteObjects([w.cam], 0)
    cam = copy[0] if isinstance(copy, (list, tuple)) else copy
    check(cam != w.cam and s.getObjectType(cam) == s.object_visionsensor_type, 'invalid passive sensor')
    try:
        s.setObjectParent(cam, -1, True)
        s.setIntArray2Property(cam, 'resolution', [1280, 960])
        s.setObjectFloatParam(cam, s.visionfloatparam_perspective_angle, float(np.deg2rad(70)))
        check(w.call('drawTemporalMaterial') is True, 'print refused')
        for i, view in enumerate(poses):
            desired = np.asarray(view['matrix']) if i else original
            s.setObjectMatrix(cam, -1, desired.ravel().tolist())
            actual = np.asarray(s.getObjectMatrix(cam, -1)).reshape(3, 4)
            check(np.allclose(actual, desired, atol=1.e-8, rtol=0), 'passive view readback')
            s.handleVisionSensor(cam)
            rgb, a = s.getVisionSensorImg(cam)
            depth, b = s.getVisionSensorDepth(cam, 1)
            check(list(a) == list(b) == [1280, 960] and s.getSimulationTime() == stamp, 'invalid exposure')
            file = path/f'{i:02d}.npz'
            with file.open('xb') as f:
                np.savez_compressed(f, rgb=np.frombuffer(bytes(rgb), np.uint8).reshape(960, 1280, 3)[::-1],
                                    depth=np.frombuffer(bytes(depth), '<f4').reshape(960, 1280)[::-1],
                                    cam_R=actual[:, :3], cam_t=actual[:, 3], q=joints, far=w.far,
                                    focal=640/np.tan(np.deg2rad(35)))
            report['frames'].append(base.sha256(file))
    finally:
        s.removeObjects([cam])
        check(w.call('setCellCertificatePrint', False) is True, 'print restore refused')
    if stage == 'open':
        report['mesh_sha256'] = record_meshes(w, path/'meshes.npz')
    check(stamp == s.getSimulationTime() and np.array_equal(joints, port.q())
          and np.array_equal(original, np.column_stack(w.camera()))
          and port.closed() == (stage == 'closed'), 'passive acquisition changed live state')
    print(stage, len(poses), 'passive views at', stamp, flush=True)


class Port(live.Port):
    def capture(self, narrow):
        frame = super().capture(narrow)
        if self.optics.phase in STAGES:
            expose(self, STAGES[self.optics.phase])
        return frame

    def verb(self, value):
        check(value == .5 and self.closures == 0, 'ECM screen forbids closure')
        return super().verb(value)


def worker(port, jobs):
    previous = live.Port
    try:
        live.Port = Port
        return live.worker(port, jobs)
    finally:
        live.Port = previous


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
