"""Screen passive observation baselines against the sealed, measured foreground."""
import argparse
import math
from pathlib import Path

import numpy as np

from design_m5_joint_view_v11 import (
    AUDIT, CENTER, OUTBOARD, REPORTS, ROOT, STUDY, frame, front_gap, load_run,
    marker_rays, project, read, sha, triangles, write,
)


SPEC = ROOT/'config/task/m5_observer_baseline_design_v12.json'
PARENT = REPORTS/'m5_joint_view_design_v11'/'registration.json'
FRACTIONS = (.25, .5, .75)
DIRECTIONS = ('camera_x', 'camera_x_y', 'camera_y', 'camera_minus_x_y',
              'camera_minus_x', 'camera_minus_x_y_minus', 'camera_minus_y', 'camera_x_minus_y')


def look_at(origin, target, image_up):
    forward = target-origin
    forward /= np.linalg.norm(forward)
    right = np.cross(image_up, forward)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(forward, right), forward))


def screen_pose(R, t, proxies, surface, rays):
    mesh = (surface-t) @ R
    points = (proxies-t) @ R
    envelopes = (rays-t) @ R
    uv = project(points)
    marker_uv = project(envelopes)
    proxy_margin = float(np.minimum(uv, 2*CENTER-1-uv).min())
    marker_margin = float(np.minimum(marker_uv, 2*CENTER-1-marker_uv).min())
    frame_ok = bool((points[:, 2] > 0).all() and (envelopes[..., 2] > 0).all()
                    and min(proxy_margin, marker_margin) >= 4)
    gaps = [front_gap(p, mesh) for p in points]
    blocking = sum(g is not None and g > .0005 for g in gaps)
    any_foreground = sum(g is not None and g > 0 for g in gaps)
    return dict(proxy_min_edge_px=proxy_margin, marker_min_edge_px=marker_margin,
                in_frame=frame_ok, blocked_proxies=blocking,
                signed_proxy_gaps_mm=[None if g is None else 1e3*g for g in gaps],
                no_nearer_mesh_sample=any_foreground == 0, candidate=frame_ok and blocking == 0)


def design(R0, t0, target, proxies, surface, rays):
    sample = []
    for i, direction in enumerate(DIRECTIONS):
        angle = i*math.pi/4
        delta = R0[:, :2] @ np.array([math.cos(angle), math.sin(angle)])
        for mm in (range(0, 201, 5) if i == 0 else range(5, 201, 5)):
            t = t0+delta*(mm/1000)
            R = look_at(t, target, R0[:, 1])
            sample.append(dict(direction=direction if mm else 'origin', baseline_mm=mm,
                               **screen_pose(R, t, proxies, surface, rays)))

    def pose_record(row):
        if row is None:
            return None
        angle = (DIRECTIONS.index(row['direction'])*math.pi/4
                 if row['direction'] != 'origin' else 0.)
        xy = row['baseline_mm']*np.array([math.cos(angle), math.sin(angle)])
        t = t0+R0[:, :2] @ (xy/1000)
        R = look_at(t, target, R0[:, 1])
        return dict(**row, translation_v9_xy_mm=xy.tolist(), camera_world_m=t.tolist(),
                    camera_to_world_R=R.tolist(),
                    viewing_direction_change_deg=math.degrees(math.acos(
                        float(np.clip(R0[:, 2] @ R[:, 2], -1., 1.)))))

    clear = [row for row in sample if row['candidate']]
    best = min(clear, key=lambda row: row['baseline_mm'], default=None)
    no_nearer = min((row for row in clear if row['no_nearer_mesh_sample']),
                    key=lambda row: row['baseline_mm'], default=None)
    nearest_by_direction = {}
    for direction in DIRECTIONS:
        nearest = next((row for row in clear if row['direction'] in (direction, 'origin')), None)
        nearest_by_direction[direction] = None if nearest is None else nearest['baseline_mm']
    return dict(shortest_sampled_candidate=pose_record(best),
                shortest_sampled_with_no_nearer_mesh=pose_record(no_nearer),
                first_clear_baselines_mm=nearest_by_direction, samples=sample)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v9-frames', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    parent = read(PARENT)
    if any(sha(ROOT/k) != v for k, v in parent['sources'].items()):
        raise ValueError('v11 source or evidence pin changed')
    run = load_run(OUTBOARD, 'outboard_review_v9')
    decision, opt = (OUTBOARD/f for f in ('decision.json', 'optical.json'))
    if sha(opt) != read(decision)['optical_sha256'] or sha(OUTBOARD/'nominal.json') != read(decision)['nominal_sha256']:
        raise ValueError('outboard optical seal changed')
    pin = read(opt)['review']
    identity, native, im, z, focal, far = frame(run, pin, a.v9_frames)
    audit = read(AUDIT/'diagnostic.json')['views']['v9']
    if identity != parent['review_frame_sha256'] or identity != audit['frame_sha256']:
        raise ValueError('wrong optical exposure for the design')
    R0, t0 = np.asarray(pin['camera_R']), np.asarray(pin['camera_t'])
    with np.load(a.v9_frames/'035_review.npz', allow_pickle=False) as f:
        rays = np.stack(list(marker_rays(native, f['tcp_local'], R0, t0).values()))

    proxy_camera = []
    meshes = []
    for lane in (2, 3):
        hint = audit['row9_search'][str(lane)]
        p8, p10 = (np.asarray(hint[k]) for k in ('row8_median_camera_m', 'row10_median_camera_m'))
        proxy_camera.extend((1-q)*p8+q*p10 for q in FRACTIONS)
        meshes.append(triangles(im, z, focal, far, lane))
    proxies = np.asarray(proxy_camera) @ R0.T + t0
    surface = np.concatenate(meshes) @ R0.T + t0
    target = (proxies.mean(axis=0)+native['tip'])/2

    study = read(STUDY)
    historical = {}
    for pose in study['candidates']:
        camera = read(REPORTS/(pose['name']+'.json'))['initial_view_readback']
        if camera['target'] != pose['pose']:
            raise ValueError('historical pose no longer matches')
        historical[pose['name']] = float(1e3*np.linalg.norm(np.asarray(camera['applied_t'])-t0))
    max_catalog = max(historical.values())

    a.out.mkdir(exist_ok=False)
    paths = (SPEC, PARENT, opt, Path(__file__).resolve())
    write(a.out/'registration.json', dict(protocol=read(SPEC), review_frame_sha256=identity,
          sources={f.relative_to(ROOT).as_posix(): sha(f) for f in paths}))
    result = design(R0, t0, target, proxies, surface, rays)
    best = result['shortest_sampled_candidate']
    result.update(historical_baselines_mm=historical, largest_catalog_baseline_mm=max_catalog,
                  observer_outside_sampled_catalog=best is not None and best['baseline_mm'] > max_catalog,
                  proxy_order=[[lane, q] for lane in (2, 3) for q in FRACTIONS],
                  target_world_m=target.tolist(), authorizes_motion=False)
    write(a.out/'design.json', result)


if __name__ == '__main__':
    main()
