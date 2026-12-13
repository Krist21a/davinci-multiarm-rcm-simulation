"""Bounded, protected ECM station comparison on known P1 fixtures."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_fast_equivalence as fast
from run_phase4_fast_equivalence import ROOT, base, check, pairs, pilot, plain
import render_twin_unprinted as stereo

SPEC = ROOT/'config/task/phase4_review_station_v1.json'
PREV = ROOT/'validation/task/phase4_wide_v1/read.json'


def registration(build):
    batch = fast.registration(build)
    cfg = base.load(SPEC)
    check(base.sha256(PREV) == cfg['previous'] and len(cfg['poses']) == 9
          and all(rows[0]['reply']['action'] == 'UNKNOWN' for rows in base.load(PREV)['rows'].values()),
          'unexpected previous sensor')
    batch.update(stage=cfg['id'], stations=cfg)
    for path in [Path(__file__), Path(stereo.__file__), SPEC, PREV, ROOT/'scripts/learn/phase4_wide_check.py']:
        batch['acquisition_sources'][path.relative_to(ROOT).as_posix()] = base.sha256(path)
    return batch


def snap(trial, pose, seed, output):
    p, w = trial.port, trial.w
    s, cam = w.sim, w.cam
    check(p.closed() and p.safe() and w.command(w.view, *pose, n=0)
          and np.allclose(w.target_of(w.view), pose, rtol=0, atol=1e-6) and p.safe(), 'ECM refusal')
    angle = s.getObjectFloatParam(cam, s.visionfloatparam_perspective_angle)
    check(abs(angle-np.deg2rad(70)) < 1e-6 and w.far == .3, 'wide optics')
    old = list(s.getVisionSensorRes(cam))
    K = [1280,960,640/np.tan(np.deg2rad(35)),w.far]
    try:
        s.setIntArray2Property(cam, 'resolution', K[:2])
        s.handleVisionSensor(cam)
        im, size = s.getVisionSensorImg(cam)
        z, size2 = s.getVisionSensorDepth(cam, 1)
        check(list(size) == list(size2) == K[:2], 'wrong resolution')
        R, t = w.camera()
    finally:
        s.setIntArray2Property(cam, 'resolution', old)
    rgb = np.frombuffer(im, np.uint8).reshape(960,1280,3)[::-1]
    raw = np.frombuffer(z, '<f4').reshape(960,1280)[::-1]
    _, a, valid = stereo.make_stream_rgbd(rgb, raw, K, .0005, seed)
    b = raw+np.random.default_rng(seed).standard_normal(raw.shape,dtype=np.float32)*.0005
    good = np.isfinite(raw) & (raw > 0) & (raw < w.far-1e-6) & (b > 0) & (b < w.far)
    b[~good] = 0
    with output.open('xb') as f:
        np.savez(f, rgb=rgb, original_correlated_dropout=a, native_independent=b,
                 correlated_valid=valid, independent_valid=good)
    return dict(pose=pose, seed=seed, R=R.tolist(), t=t.tolist(), K=K,
                file=output.name, sha256=base.sha256(output))


def worker(port, jobs):
    check(len(jobs) == 1, 'one probe per station lane')
    a = jobs[0][0]
    root = a.out/'station'
    root.mkdir()
    cfg = base.load(SPEC)
    seed = cfg['seed_base']+10*base.load(fast.SPEC)['names'].index(a.challenge)
    frames = []
    physical = pairs.sensor.capture

    def sweep(trial, log, role, rng, spec):
        result = physical(trial, log, role, rng, spec)
        if role != 'review':
            return result
        p, w = trial.port, trial.w
        index = len(frames)
        stamp, q, jaw = w.sim.getSimulationTime(), p.q(), p.grip()
        home = w.target_of(w.view)
        check(np.allclose(home, cfg['poses'][0], rtol=0, atol=1e-6), 'bad initial view')
        row = dict(stamp=stamp, key=result, views=[])
        frames.append(row)
        for i, pose in enumerate(cfg['poses']):
            row['views'].append(snap(trial, pose, seed+index, root/f'view{i}_{index}.npz'))
            check(w.sim.getSimulationTime() == stamp and np.array_equal(q,p.q())
                  and np.array_equal(jaw,p.grip()), 'changed specimen hold')
        check(w.command(w.view, *home, n=0) and p.safe() and p.closed()
              and np.allclose(home, w.target_of(w.view), rtol=0, atol=1e-6), 'bad return')
        return result

    try:
        with patch.object(plain,'PlainWorld',fast.FastWorld), patch.object(pairs.sensor,'capture',sweep):
            return pairs.worker(port, jobs)
    finally:
        base.write(root/'views.json', frames)


if __name__ == '__main__':
    p = pilot.parser()
    p.add_argument('--build', type=Path, required=True)
    args = p.parse_args()
    pilot.collect(args, registration(args.build), worker)
