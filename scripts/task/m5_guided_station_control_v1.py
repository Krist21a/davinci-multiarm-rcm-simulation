"""Dense retained-print station exposure and corrected alignment for the opt-in +3 degree view."""
import numpy as np

from run_cut_task import sha256
from m5_guided_station_alignment_v1 import estimate_alignment

NATIVE = [1280, 960]
DENSE = [2560, 1920]


def expose(w):
    s, cam = w.sim, w.cam
    param = s.visionfloatparam_perspective_angle
    tick, epoch = w.tick, w._alignment_epoch
    time, (R, t) = s.getSimulationTime(), w.camera()
    angle = s.getObjectFloatParam(cam, param)
    if (list(s.getVisionSensorRes(cam)) != NATIVE or (w.W, w.H) != tuple(NATIVE)
            or abs(angle - np.deg2rad(70)) > 1e-6 or not w.jaws_closed()):
        raise ValueError('unregistered closed alignment optics')
    rgb0, z0 = np.asarray(w.image).copy(), w.depth.copy()
    W, H = DENSE
    try:
        s.setIntArray2Property(cam, 'resolution', DENSE)
        if not w.call('drawRetainedPrintV7', True):
            raise ValueError('station print refused')
        s.handleVisionSensor(cam)
        rgb, rgb_res = s.getVisionSensorImg(cam)
        depth, depth_res = s.getVisionSensorDepth(cam, 1)
        if any(list(d) != DENSE for d in (rgb_res, depth_res, s.getVisionSensorRes(cam))) or s.getObjectFloatParam(cam, param) != angle:
            raise ValueError('station exposure optics changed')
        rgb = np.frombuffer(bytes(rgb), np.uint8).reshape(H, W, 3)[::-1]
        depth = np.frombuffer(bytes(depth), '<f4').reshape(H, W)[::-1]
    finally:
        s.setIntArray2Property(cam, 'resolution', NATIVE)
        if not w.call('drawRetainedPrintV7', False):
            raise ValueError('station print restore refused')
        w.render()
    if (w.tick != tick or w._alignment_epoch != epoch or s.getSimulationTime() != time
            or not w.jaws_closed() or list(s.getVisionSensorRes(cam)) != NATIVE
            or s.getObjectFloatParam(cam, param) != angle
            or not all(np.array_equal(a, b) for a, b in zip((R, t), w.camera(), strict=True))
            or not np.array_equal(rgb0, np.asarray(w.image)) or not np.array_equal(z0, w.depth)):
        raise ValueError('station exposure did not restore native frame and state')
    return rgb, depth, W/2/np.tan(angle/2), R, t


def corrected_geometry(w, native, read_station, limit):
    if not w._has_cut:
        return native
    if native is None or not native[-1] or not w.jaws_closed() or w.awaiting_new_slit:
        return None
    est = w._last_est or {}
    cut = est.get('cut') or {}
    if (not w._fix_valid() or w._fix['tick'] != w.tick or not cut.get('front_valid')
            or cut.get('mode') not in ('slit', 'bank_slit')):
        return None
    front, tip, direction, lateral, _, axes_ok = native
    normal = w._fix['normal']
    result = read_station(front, direction, normal)
    if not result['valid']:
        return None
    shift = result['correction_m']
    if not np.isfinite(shift) or abs(shift) > limit:
        return None
    q = np.cross(normal, direction)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-9:
        return None
    corrected = front + shift*q/norm
    jaw = np.asarray(est['scissors']['jaw_axis'], dtype=float)
    cross = float(np.linalg.norm(np.cross(corrected-tip, jaw/np.linalg.norm(jaw))))
    if not np.isfinite(cross):
        return None
    return corrected, tip, direction, lateral, cross, axes_ok


def install_station_alignment(w, spec, limit):
    e = w.perc_cfg.get('camera_pose_error') or {}
    if w.perc_cfg['depth_noise_m'] or e.get('rot_deg', 0.) or e.get('trans_m', 0.):
        raise ValueError('station development runner supports only registered nominal optics')
    base = w.precision_geometry

    def read_station(front, direction, normal):
        rgb, z, f, R, t = expose(w)
        result = estimate_alignment(rgb, z, f, w.far, R, t, front, direction, normal, spec)
        frame = w.args.evidence_out/f'{w.tick:03d}_station_align.npz'
        with frame.open('xb') as fp:
            np.savez_compressed(fp, rgb=rgb, depth=z, focal=f, far=w.far, cam_R=R, cam_t=t,
                                front=front, direction=direction, normal=normal)
        w.event_log.append(dict(event='v26_station_sample', tick=w.tick, file=frame.name,
                                frame_sha256=sha256(frame), **result))
        return result

    def precision():
        g = corrected_geometry(w, base(), read_station, limit)
        if w._has_cut:
            w.event_log.append(dict(event='v26_station_precision', tick=w.tick, accepted=g is not None))
        return g

    w.precision_geometry = precision
