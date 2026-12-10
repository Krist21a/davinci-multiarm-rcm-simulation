"""Reject geometrically blocked review poses using measured surfaces, not truth."""
import argparse
import math
from pathlib import Path

import numpy as np

from audit_m5_review_visibility_v10 import NAMES, REPORTS, frame, load_run
from replay_m5_retained_print_v7 import ROOT, read, sha, write
from cut_perception import MARKER_OFFS, MARKER_RADIUS
from m5_outboard_review_v9 import decode_outboard

SPEC = ROOT/'config/task/m5_joint_view_design_v11.json'
STUDY = REPORTS/'m5b_ecm_view_study_v1_selection.json'
AUDIT = REPORTS/'m5_review_visibility_audit_v10'
OUTBOARD = REPORTS/'m5_outboard_review_v9_nominal'
CENTER = np.array([1280., 960.])
FOCAL = CENTER[0]/math.tan(math.pi/6)


def project(p, focal=FOCAL):
    return CENTER-focal*p[..., :2]/p[..., 2, None]


def triangles(im, z, f, far, lane):
    """Measured mesh only: no fill across absent samples or a depth jump."""
    y, x = np.indices(z.shape)
    code = decode_outboard(im)
    valid = (code == 4*8+lane) & (z > 0) & (z < far*.999)
    px = np.stack(((CENTER[0]-x)*z/f, (CENTER[1]-y)*z/f, z), axis=-1)
    verts = ((np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:]),
             (np.s_[:-1, :-1], np.s_[1:, 1:], np.s_[1:, :-1]))
    surface = []
    for parts in verts:
        hit = np.logical_and.reduce([valid[p] for p in parts])
        hit &= np.ptp([z[p] for p in parts], axis=0) <= .0005
        surface.append(np.stack([px[s][hit] for s in parts], axis=1))
    return np.concatenate(surface)


def front_gap(proxy, surface):
    """Camera-space depth gap at the pixel ray of a proxy (perspective-correct)."""
    if proxy[2] <= 0:
        return None
    surface = surface[np.all(surface[..., 2] > 0, axis=1)]
    if not len(surface):
        return None
    plane = surface[..., :2]/surface[..., 2, None]
    uv = proxy[:2]/proxy[2]
    a, b, c = plane.transpose(1, 0, 2)
    e, f, g = b-a, c-a, uv-a
    cross = lambda x, y: x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0]
    det = cross(e, f)
    nonzero = abs(det) > 1e-14
    safe = np.where(nonzero, det, 1.)
    u, v = cross(g, f)/safe, cross(e, g)/safe
    inside = nonzero & (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8)
    if not inside.any():
        return None
    weights = np.column_stack((1-u-v, u, v))[inside]
    depths = 1/np.sum(weights/surface[inside, :, 2], axis=1)
    return float(proxy[2]-depths.min())


def marker_rays(native, tcp, R, t):
    tip_z = float((np.asarray(native['tip'])-t) @ R[:, 2])
    f = 640/math.tan(math.radians(35))
    rays = {}
    for n, offset in zip(NAMES, MARKER_OFFS, strict=True):
        bound = np.linalg.norm(np.asarray(offset)-tcp)+MARKER_RADIUS
        z = np.array([tip_z-bound, tip_z+bound])
        if (z <= 0).any():
            raise ValueError('invalid optical marker depth envelope')
        uv = np.asarray(native[n+'_uv'])
        points = z[:, None] * np.r_[([640., 480.]-uv)/f, 1.]
        rays[n] = points @ R.T + t
    return rays


def assess(R, t, proxies, foreground, markers):
    per_lane = {}
    for lane, pts in proxies.items():
        surf = (foreground[lane]-t) @ R
        results = []
        for p in (pts-t) @ R:
            uv = project(p)
            seen = bool(p[2] > 0 and (uv >= 0).all() and (uv < 2*CENTER).all())
            delta = front_gap(p, surf)
            results.append(dict(uv=uv.tolist(), in_frame=seen,
                                nearer_surface_mm=None if delta is None else 1000*delta,
                                covering_row8=bool(delta is not None and delta >= .0005)))
        per_lane[lane] = results
    framed = {}
    for k, rays in markers.items():
        p = (rays-t) @ R
        uv = project(p)
        clearance = float(np.min(np.minimum(uv, 2*CENTER-1-uv)))
        framed[k] = dict(endpoints_uv=uv.tolist(), center_clearance_px=clearance,
                         in_frame=bool((p[:, 2] > 0).all() and clearance >= 4))
    all_markers = all(m['in_frame'] for m in framed.values())
    clear = all(r['in_frame'] and not r['covering_row8'] for lane in per_lane.values() for r in lane)
    return dict(lanes=per_lane, marker_envelopes=framed, all_markers_framed=all_markers,
                all_proxies_not_covered=clear, candidate=all_markers and clear)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v9-frames', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    study = read(STUDY)
    names = [c['name'] for c in study['candidates']]
    if names != [f'm5b_ecm_view_study_v1_c{i:02d}' for i in range(13)]:
        raise ValueError('unexpected historical view list')
    files = [REPORTS/(name+'.json') for name in names]
    data = [read(f) for f in files]
    pinned_report = read(OUTBOARD/'decision.json')
    if (sha(OUTBOARD/'nominal.json') != pinned_report['nominal_sha256']
            or sha(OUTBOARD/'optical.json') != pinned_report['optical_sha256']):
        raise ValueError('outboard run seal mismatch')
    hints = read(AUDIT/'diagnostic.json')['views']['v9']
    pin = read(OUTBOARD/'optical.json')['review']
    run = load_run(OUTBOARD, 'outboard_review_v9')
    identity, native, im, depth, focal, far = frame(run, pin, a.v9_frames)
    if identity != hints['frame_sha256'] or hints['optical_sha256'] != pinned_report['optical_sha256']:
        raise ValueError('search proxies are not for the sealed frame')
    a.out.mkdir(exist_ok=False)
    deps = (SPEC, Path(__file__).resolve(), STUDY, *files, AUDIT/'diagnostic.json', AUDIT/'registration.json',
            OUTBOARD/'decision.json', *(Path(__file__).with_name(n) for n in ('audit_m5_review_visibility_v10.py',
            'replay_m5_retained_print_v7.py', 'replay_m5_lateral_review_v8.py')),
            *(ROOT/'scripts/vision'/n for n in ('m5_outboard_review_v9.py', 'cut_perception.py')))
    write(a.out/'registration.json', dict(protocol=read(SPEC), review_frame_sha256=identity,
                                          sources={q.resolve().relative_to(ROOT).as_posix(): sha(q) for q in deps}))
    R0, t0 = np.asarray(pin['camera_R']), np.asarray(pin['camera_t'])
    with np.load(a.v9_frames/'035_review.npz', allow_pickle=False) as f:
        tcp = f['tcp_local']
    rays = marker_rays(native, tcp, R0, t0)
    proxies, surfaces = {}, {}
    for lane in (2, 3):
        hint = hints['row9_search'][str(lane)]
        p8, p10 = (np.asarray(hint[k]) for k in ('row8_median_camera_m', 'row10_median_camera_m'))
        proxies[lane] = np.array([(1-q)*p8+q*p10 for q in (.25, .5, .75)]) @ R0.T + t0
        surfaces[lane] = triangles(im, depth, focal, far, lane) @ R0.T + t0
    results = []
    for candidate, r in zip(study['candidates'], data, strict=True):
        pose = r['initial_view_readback']
        if r['final_state'] != 'DONE' or r['error'] or pose['target'] != candidate['pose']:
            raise ValueError(f'no matching historical readback for {candidate["name"]}')
        R, t = np.asarray(pose['applied_R']), np.asarray(pose['applied_t'])
        if not np.allclose(R.T@R, np.eye(3), atol=1e-6) or np.linalg.det(R) <= 0:
            raise ValueError('invalid camera rotation')
        results.append(dict(name=candidate['name'], target=candidate['pose'],
                            **assess(R, t, proxies, surfaces, rays)))
    write(a.out/'design.json', dict(views=results, measured_triangles={k: len(v) for k, v in surfaces.items()},
                                   candidate_names=[r['name'] for r in results if r['candidate']],
                                   authorizes_motion=False))


if __name__=='__main__':
    main()
