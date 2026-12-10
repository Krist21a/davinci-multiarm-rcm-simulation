"""Screen camera origins sampled from the measured free-depth cone."""
import argparse
from pathlib import Path

import numpy as np

from design_m5_joint_view_v11 import front_gap, triangles
from design_m5_observer_baseline_v12 import look_at
from replay_m5_retained_print_v7 import ROOT, read, sha, write
from screen_m5_static_observer_v14 import SIZE


SPEC = ROOT/'config/task/m5_aperture_origin_screen_v15.json'
OLD = ROOT/'validation/task/m5_static_observer_screen_v14'
V9 = ROOT/'validation/task/m5_outboard_review_v9_nominal'
PLANES = (30, 50, 70, 90, 105)


def decision_report(layout_screen, path):
    rows = layout_screen['rows']
    framed = [r for r in rows if r['framing_pass']]
    best = min((r['known_fold_blocked_proxies'] for r in framed), default=None)
    return dict(layout_screen_sha256=sha(path),
                status='STATIC_CAPTURE_REQUIRED' if layout_screen['nominated_to_render'] else 'NO_RENDER',
                **{k: v for k, v in layout_screen.items() if k != 'rows'},
                per_plane=[dict(plane_mm=z,
                                free_origin_rays=sum(r['plane_mm'] == z and r['origin_ray_clear'] for r in rows),
                                framed=sum(r['plane_mm'] == z for r in framed))
                           for z in PLANES],
                fewest_blocked_material_proxies=best,
                closest_ids=[r['id'] for r in framed if r['known_fold_blocked_proxies'] == best],
                rendered=False, authorizes_motion=False)


def project(points, focal, center):
    return center-focal*points[..., :2]/points[..., 2, None]


def load_ref(static, coded):
    spec = read(SPEC)
    if (any(sha(ROOT/k) != v for k, v in spec['inputs'].items())
            or sha(static) != spec['frame_sha256']['v9_static']
            or sha(coded) != spec['frame_sha256']['v9_coded']):
        raise ValueError('registered source pin changed')
    return spec


def prepare(folder, static, coded):
    spec = load_ref(static, coded)
    baseline = read(OLD/'layout.json')
    points = {k: np.asarray(p) for k, p in baseline['points_world_m'].items()}
    material = np.stack([p for k, p in points.items() if k.startswith('row9_')])
    markers = np.stack([p for k, p in points.items() if k.startswith('marker_')])
    center = np.array(SIZE)/2
    control, = [p for p in baseline['poses'] if p['id'] == 'v9_native_reference']
    with np.load(static, allow_pickle=False) as f:
        R0, t0, z0 = (f[k] for k in ('cam_R', 'cam_t', 'depth'))
        focal, far = f['focal'].item(), f['far'].item()
    with np.load(coded, allow_pickle=False) as f:
        if (not np.allclose(R0, f['cam_R'], atol=1e-8, rtol=0)
                or not np.allclose(t0, f['cam_t'], atol=1e-8, rtol=0)):
            raise ValueError('sealed images do not share the v9 camera pose')
        R, t = f['cam_R'], f['cam_t']
        parts = [triangles(f['rgb'], f['depth'], f['focal'].item(), f['far'].item(), lane)
                 for lane in (2, 3)]
        mesh = np.concatenate(parts) @ R.T + t
    uv = project((np.stack(list(points.values()))-t0) @ R0, focal, center)
    low = np.maximum(2., uv.min(0)-40)
    high = np.minimum(np.asarray(SIZE)-3, uv.max(0)+40)
    xs, ys = (np.rint(np.linspace(lo, hi, 7)).astype(int) for lo, hi in zip(low, high, strict=True))
    target = (material.mean(0)+markers.mean(0))/2
    rows = []
    for plane in PLANES:
        for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
            z = plane/1000
            box = z0[y-2:y+3, x-2:x+3]
            measured_free = bool((np.isfinite(box) & (box > 0) & (box <= np.float32(far))
                                  & (box >= z+.01)).all())
            origin = np.array([*(center-[x, y])*z/focal, z]) @ R0.T + t0
            record = dict(id=f'origin_z{plane:03d}_grid{i:02d}', plane_mm=plane,
                          source_uv=[int(x), int(y)], origin_ray_clear=measured_free,
                          framing_pass=False, clear_of_measured_fold=False)
            rows.append(record)
            if not measured_free:
                continue
            R = look_at(origin, target, R0[:, 1])
            pos = (np.stack(list(points.values()))-origin) @ R
            if not ((pos[:, 2] > 0) & (pos[:, 2] < far)).all():
                continue
            proj = np.rint(project(pos, focal, center))
            framed = bool((proj >= 1).all() and (proj < 2*center-1).all())
            record['framing_pass'] = framed
            if not framed:
                continue
            local_mesh = (mesh-origin) @ R
            gaps = [front_gap(p, local_mesh) for p in (material-origin) @ R]
            record.update(known_fold_blocked_proxies=sum(d is not None and d > 0 for d in gaps),
                          clear_of_measured_fold=all(d is None or d <= 0 for d in gaps),
                          baseline_mm=float(1e3*np.linalg.norm(origin-t0)), R=R.tolist(), t=origin.tolist())
    survivors = [r for r in rows if r['clear_of_measured_fold']]
    picks = survivors
    if len(survivors) > 40:
        picks = [r for z in PLANES for r in [x for x in survivors if x['plane_mm'] == z][:8]]
    folder.mkdir(exist_ok=False)
    source = Path(__file__).resolve()
    write(folder/'registration.json', dict(protocol=spec, source_sha256=sha(source)))
    write(folder/'layout.json', dict(hfov_deg=60, size=list(SIZE), poses=[control]+picks,
                                    points_world_m={k: p.tolist() for k, p in points.items()}))
    decision = dict(grid_size=len(rows), free_origin_rays=sum(r['origin_ray_clear'] for r in rows),
                    framed=sum(r['framing_pass'] for r in rows), fold_clear=len(survivors),
                    nominated_to_render=len(picks), deferred=len(survivors)-len(picks),
                    rows=rows)
    screen = folder/'layout_screen.json'
    write(screen, decision)
    result = decision_report(decision, screen)
    write(folder/'decision.json', result)
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for item in ('folder', 'static-reference', 'coded-reference'):
        p.add_argument('--'+item, required=True, type=Path)
    a = p.parse_args()
    prepare(a.folder, a.static_reference, a.coded_reference)


if __name__ == '__main__':
    main()
