"""Capture sealed RGB-D from the stopped reference scene at frozen poses."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

from replay_m5_retained_print_v7 import ROOT, read, sha, write

sys.path.insert(0, str(ROOT/'scripts/build'))
from simtools import ARTICULATED_SCENE, add_arguments, aliases, connect, load_scene  # noqa: E402

SPEC = ROOT/'config/task/m5_static_observer_screen_v14.json'


def acquire(s, sensor, pose, folder, w, h, far):
    R, t = np.asarray(pose['R']), np.asarray(pose['t'])
    M = np.column_stack((R, t))
    s.setObjectMatrix(sensor, -1, M.ravel().tolist())
    actual = np.asarray(s.getObjectMatrix(sensor, -1)).reshape(3, 4)
    if not np.allclose(actual, M, atol=1e-8, rtol=0):
        raise ValueError('static observer pose mismatch')
    s.handleVisionSensor(sensor)
    rgb, size_rgb = s.getVisionSensorImg(sensor)
    depth, size_d = s.getVisionSensorDepth(sensor, 1)
    if list(size_rgb) != [w, h] or list(size_d) != [w, h]:
        raise ValueError('unexpected static exposure dimensions')
    angle = s.getObjectFloatParam(sensor, s.visionfloatparam_perspective_angle)
    if abs(angle-math.pi/3) > 1e-6:
        raise ValueError('native static observer angle mismatch')
    f = w/2/math.tan(angle/2)
    path = folder/(pose['id']+'.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream, rgb=np.frombuffer(bytes(rgb), np.uint8).reshape(h,w,3)[::-1],
                            depth=np.frombuffer(bytes(depth), '<f4').reshape(h,w)[::-1],
                            cam_R=actual[:,:3], cam_t=actual[:,3], focal=f, far=far, hfov_rad=angle)
    return dict(id=pose['id'], file=path.name, sha256=sha(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--frames', type=Path, required=True)
    a = p.parse_args()
    layout = a.folder/'layout.json'
    plan, config = read(SPEC), read(layout)
    scene_hash = sha(ARTICULATED_SCENE)
    if (sha(layout) != 'd49d5368e852f057ad26f8f58a036913cf9eab59fd5340d22ff966e56c8d94c5'
            or scene_hash != plan['sources'][ARTICULATED_SCENE.relative_to(ROOT).as_posix()]
            or config['size'] != [640, 480] or config['hfov_deg'] != 60 or len(config['poses']) != 43
            or (a.folder/'capture.json').exists()):
        raise ValueError('unregistered static capture')
    a.frames.mkdir(exist_ok=False)
    result = dict(scene_sha256=scene_hash, layout_sha256=sha(layout), rows=[], error=None,
                  stopped_state_preserved=False, capture_source_sha256=sha(Path(__file__)))
    c = s = sensor = None
    try:
        c, s = connect(a)
        if s.getSimulationState() != s.simulation_stopped:
            raise RuntimeError('owned simulator is not stopped')
        load_scene(c, s, a, ARTICULATED_SCENE, 'm5_static_observer_v14.ttt')
        base = aliases(s)['EndoscopeCamera']
        before = s.getObjectMatrix(base, -1)
        stamp = s.getSimulationTime()
        near = s.getObjectFloatParam(base, s.visionfloatparam_near_clipping)
        far = s.getObjectFloatParam(base, s.visionfloatparam_far_clipping)
        copied, = s.copyPasteObjects([base], 0)
        if copied == base:
            raise ValueError('sensor copy did not create a new object')
        sensor = copied
        if s.getObjectType(sensor) != s.object_visionsensor_type:
            raise ValueError('passive copy is not a vision sensor')
        s.setObjectParent(sensor, -1, True)
        s.setObjectFloatParam(sensor, s.visionfloatparam_perspective_angle, math.pi/3)
        s.setIntArray2Property(sensor, 'resolution', config['size'])
        if (list(s.getVisionSensorRes(sensor)) != config['size']
                or s.getObjectFloatParam(sensor, s.visionfloatparam_near_clipping) != near
                or s.getObjectFloatParam(sensor, s.visionfloatparam_far_clipping) != far):
            raise ValueError('unexpected clone optics')
        result.update(near_m=near, far_m=far, simulation_time=stamp)
        for pose in config['poses']:
            result['rows'].append(acquire(s, sensor, pose, a.frames, *config['size'], far))
        result['stopped_state_preserved'] = (s.getSimulationState() == s.simulation_stopped
            and s.getSimulationTime() == stamp and s.getObjectMatrix(base, -1) == before)
        if not result['stopped_state_preserved']:
            raise ValueError('original camera or simulation state changed')
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            if sensor is not None:
                s.removeObjects([sensor])
        finally:
            if c is not None:
                c.socket.close(linger=0)
                c.context.term()
            write(a.folder/'capture.json', result)
    print(len(result['rows']), result['error'], flush=True)
    return int(result['error'] is not None)


if __name__ == '__main__':
    raise SystemExit(main())
