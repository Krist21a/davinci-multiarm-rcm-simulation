"""Native markerless ECM exposures with sensor data separated from audit data."""
import numpy as np

from phase4_specimen import base, check, cut


def capture(trial, log, role, rng, spec):
    w, p = trial.w, trial.port
    s, cam = w.sim, w.cam
    width, height, angle = spec['views'][role]
    check(p.safe() and np.allclose(w.target_of(w.view), trial.plan['views']['ecm_'+role], rtol=0, atol=1e-6),
          'unverified ECM pose')
    check(not w.markers and (role == 'work' or p.closed()), 'marker or open review')
    t0, q0, jaws = s.getSimulationTime(), p.q().copy(), p.grip().copy()
    key = s.visionfloatparam_perspective_angle
    old = list(s.getVisionSensorRes(cam)), s.getObjectFloatParam(cam, key)
    try:
        s.setObjectFloatParam(cam, key, float(np.deg2rad(angle)))
        s.setIntArray2Property(cam, 'resolution', [width, height])
        s.handleVisionSensor(cam)
        im, shape = s.getVisionSensorImg(cam)
        dep, shape2 = s.getVisionSensorDepth(cam, 1)
        check(list(shape) == list(shape2) == [width, height]
              and abs(s.getObjectFloatParam(cam, key)-np.deg2rad(angle)) < 1e-6, 'camera drift')
        rgb = np.frombuffer(bytes(im), np.uint8).reshape(height, width, 3)[::-1]
        z = np.frombuffer(bytes(dep), '<f4').reshape(height, width)[::-1]
        valid = np.isfinite(z) & (z > 0) & (z < w.far-1e-6)
        noisy = z+rng.standard_normal(z.shape, dtype=np.float32)*spec['sigma_m']
        valid &= (noisy > 0) & (noisy < w.far)
        noisy[~valid] = 0
        R, t = w.camera()
    finally:
        s.setObjectFloatParam(cam, key, old[1])
        s.setIntArray2Property(cam, 'resolution', old[0])
    check(t0 == s.getSimulationTime() and np.array_equal(q0, p.q())
          and np.array_equal(jaws, p.grip()), 'unsynchronised frame')
    idx = len(log['captures'])
    name = f'{idx:03d}_{role}'
    out = w.args.out/(name+'.npz')
    with out.open('xb') as f:
        np.savez_compressed(f, rgb=rgb, depth=noisy, valid=valid)
    pin = base.sha256(out)
    log['captures'][name] = dict(sha256=pin, closed=p.closed(), stamp=t0, role=role,
                                 focal=width*.5/np.tan(np.deg2rad(angle/2)), cam_R=R.tolist(), cam_t=t.tolist())
    side = w.args.out/'scoring'/out.name
    with w.truth.purpose('scoring'), side.open('xb') as f:
        np.savez_compressed(f, nodes=w.nodes(), edges=w.call('tissueConstraints'), q=q0,
                            tcp=cut.grip.matrix(w, w.cutter+'_tcp'), grip=jaws,
                            frame_sha256=pin, stamp=t0)
    log['scoring_sidecars'][name] = dict(sha256=base.sha256(side))
    return name
