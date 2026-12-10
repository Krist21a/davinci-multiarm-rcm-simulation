"""Prepare and score frozen optical probes for the stopped-scene screen."""
import argparse
import math
from pathlib import Path

import numpy as np

from design_m5_joint_view_v11 import marker_rays
from design_m5_observer_baseline_v12 import DIRECTIONS, FRACTIONS, look_at
from replay_m5_retained_print_v7 import ROOT, read, sha, write


SPEC = ROOT/'config/task/m5_static_observer_screen_v14.json'
TASK = ROOT/'validation/task'
BASE = TASK/'m5_outboard_review_v9_nominal'
OLD_AUDIT = TASK/'m5_review_visibility_audit_v10'/'diagnostic.json'
V13 = TASK/'m5_passive_observer_v13_nominal'/'foreground_audit.json'
DESIGN = TASK/'m5_observer_baseline_design_v12'/'design.json'
SIZE = (640, 480)


def prepare(folder, frame):
    spec = read(SPEC)
    if any(sha(ROOT/k) != v for k, v in spec['sources'].items()) or sha(frame) != spec['reference_frame_sha256']:
        raise ValueError('historical evidence or scene pin changed')
    design, hints = read(DESIGN), read(OLD_AUDIT)['views']['v9']
    pin = read(BASE/'optical.json')['review']
    with np.load(frame, allow_pickle=False) as f:
        R0, t0, tcp = (f[k] for k in ('cam_R', 'cam_t', 'tcp_local'))
        if not np.array_equal(R0, pin['camera_R']) or not np.array_equal(t0, pin['camera_t']):
            raise ValueError('sealed camera pose mismatch')
    native, = [e['estimate']['scissors'] for e in read(BASE/'nominal.json')['perception']
               if e['tick'] == pin['tick']]
    points = {}
    for lane, group in hints['row9_search'].items():
        a, b = (np.asarray(group[k]) for k in ('row8_median_camera_m', 'row10_median_camera_m'))
        for i, q in enumerate(FRACTIONS):
            points[f'row9_proxy_{lane}_{i}'] = (((1-q)*a+q*b) @ R0.T+t0).tolist()
    for name, (a, b) in marker_rays(native, tcp, R0, t0).items():
        for i, q in enumerate((0., .25, .5, .75, 1.)):
            points[f'marker_{name}_{i}'] = ((1-q)*a+q*b).tolist()
    poses = []
    target = np.array(design['target_world_m'])
    for row in design['samples']:
        if not (row['in_frame'] and row['no_nearer_mesh_sample']):
            continue
        mm, direction = row['baseline_mm'], row['direction']
        angle = DIRECTIONS.index(direction)*math.pi/4
        t = t0 + (R0[:, :2] @ np.array([math.cos(angle), math.sin(angle)]))*(mm/1000)
        R = look_at(t, target, R0[:, 1])
        poses.append(dict(id=f'{direction}_{mm:03d}', R=R.tolist(), t=t.tolist(), baseline_mm=mm))
    best = design['shortest_sampled_with_no_nearer_mesh']
    reference, = [x for x in poses if x['id'] == f'{best["direction"]}_{best["baseline_mm"]:03d}']
    if len(poses) != 41 or not (np.allclose(reference['R'], best['camera_to_world_R'], atol=1e-12, rtol=0)
                               and np.allclose(reference['t'], best['camera_world_m'], atol=1e-12, rtol=0)):
        raise ValueError('v12 pose calculation drift')
    reference.update(R=best['camera_to_world_R'], t=best['camera_world_m'])
    v8 = read(TASK/'m5_lateral_review_v8_nominal'/'optical.json')['views']['lateral']
    for name, data in (('v8_native_reference', v8), ('v9_native_reference', pin)):
        poses.append(dict(id=name, R=data['camera_R'], t=data['camera_t'], baseline_mm=None))
    observed = read(V13)['proxies']
    control = {f'row9_proxy_{lane}_{i}': x['observed_median_depth_mm']
               for lane, group in observed.items() for i, x in enumerate(group)}
    folder.mkdir(exist_ok=False)
    write(folder/'registration.json', dict(protocol=spec, scoring_source_sha256=sha(Path(__file__))))
    write(folder/'layout.json', dict(size=list(SIZE), hfov_deg=60, poses=poses,
                                    points_world_m=points, control_id=reference['id'],
                                    reference_live_depths_mm=control))


def probe(p, z, f, far):
    h, w = z.shape
    if not (0 < p[2] < far):
        return dict(status='UNKNOWN_RANGE', foreground_pixels=None)
    uv = np.array([w/2, h/2])-f*p[:2]/p[2]
    x, y = np.rint(uv).astype(int)
    base = dict(uv_px=uv.tolist(), target_depth_mm=float(1000*p[2]), foreground_pixels=None)
    if not (1 <= x < w-1 and 1 <= y < h-1):
        return dict(base, status='OUT_OF_FRAME')
    box = z[y-1:y+2, x-1:x+2].astype(np.float64)
    good = np.isfinite(box) & (box > 0) & (box <= np.float32(far))
    if not good.all():
        return dict(base, status='UNRESOLVED_DEPTH', valid_pixels=int(good.sum()))
    blocked = int(np.count_nonzero(box < p[2]-.0005))
    return dict(base, status='BLOCKED' if blocked else 'CLEAR_STATIC_RAY',
                median_depth_mm=float(1000*np.median(box)), foreground_pixels=blocked)


def score(folder, frames):
    opt, raw = folder/'layout.json', folder/'capture.json'
    layout, captures, registration = read(opt), read(raw), read(folder/'registration.json')
    if (registration != dict(protocol=read(SPEC), scoring_source_sha256=sha(Path(__file__)))
            or captures['layout_sha256'] != sha(opt) or captures['scene_sha256'] != registration[
                'protocol']['sources']['scenes/davinci_si_articulated_verified.ttt']
            or not captures['capture_source_sha256'] == sha(Path(__file__).with_name('capture_m5_static_observer_v14.py'))
            or captures['error'] is not None or not captures['stopped_state_preserved']):
        raise ValueError('incomplete or unregistered capture')
    result = []
    for pose, item in zip(layout['poses'], captures['rows'], strict=True):
        path = frames/item['file']
        if (pose['id'] != item['id'] or path.parent != frames or sha(path) != item['sha256']):
            raise ValueError('frame identity mismatch')
        with np.load(path, allow_pickle=False) as frame:
            R, t, z, focal, far, angle = (frame[k] for k in ('cam_R', 'cam_t', 'depth', 'focal', 'far', 'hfov_rad'))
            if (z.shape != SIZE[::-1] or z.dtype != np.dtype('<f4')
                    or abs(angle.item()-math.pi/3) > 1e-6
                    or not math.isclose(focal.item(), 320/math.tan(angle.item()/2), rel_tol=1e-9)
                    or not 0 < far.item() <= .5
                    or not np.allclose(R, pose['R'], atol=1e-8, rtol=0)
                    or not np.allclose(t, pose['t'], atol=1e-8, rtol=0)):
                raise ValueError('unexpected sensor readback')
        points = {name: probe((np.asarray(p)-t) @ R, z, focal.item(), far.item())
                  for name, p in layout['points_world_m'].items()}
        status = [x['status'] for x in points.values()]
        result.append(dict(id=pose['id'], baseline_mm=pose['baseline_mm'], frame_sha256=item['sha256'],
                           probes=points, blocked=status.count('BLOCKED'),
                           unresolved=sum(x not in ('CLEAR_STATIC_RAY', 'BLOCKED') for x in status),
                           static_clear=all(x == 'CLEAR_STATIC_RAY' for x in status)))
    control, = [r for r in result if r['id'] == layout['control_id']]
    comparison = {}
    for key, live in layout['reference_live_depths_mm'].items():
        row = control['probes'][key]
        error = None if 'median_depth_mm' not in row else row['median_depth_mm']-live
        comparison[key] = dict(static_minus_live_mm=error, passed=(
            row['foreground_pixels'] == 9 and error is not None and abs(error) <= 2))
    controls_pass = all(v['passed'] for v in comparison.values())
    survivors = sorted((r for r in result if r['baseline_mm'] is not None and r['static_clear']),
                       key=lambda r: r['baseline_mm'])
    out = folder/'optical.json'
    write(out, dict(capture_sha256=sha(raw), control_comparison=comparison, poses=result))
    decision = dict(optical_sha256=sha(out), v13_obstruction_reproduced=controls_pass,
                    candidates_screened=sum(r['baseline_mm'] is not None for r in result),
                    static_survivors=[r['id'] for r in survivors],
                    nominated=survivors[0]['id'] if controls_pass and survivors else None,
                    closed_state_observed=False, authorizes_motion=False)
    write(folder/'decision.json', decision)
    print(decision, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=('prepare', 'score'))
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True, help='v9 reference frame or static capture folder')
    a = p.parse_args()
    (prepare if a.step == 'prepare' else score)(a.folder, a.data)


if __name__ == '__main__':
    main()
