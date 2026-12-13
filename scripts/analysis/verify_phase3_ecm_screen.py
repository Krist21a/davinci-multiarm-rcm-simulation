"""Audit the zero-closure ECM screen from independent RGB-D captures."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_ecm_screen as run
from run_phase3_ecm_screen import base, check, live, optics
from verify_phase3_first_closure import audit, camera
from m5_v3_controller_v7 import aligned
import cut_perception as colors


def assess(z, fk, stage):
    f, far, rgb, depth = float(z['focal']), float(z['far']), z['rgb'], z['depth']
    check(rgb.shape == (960, 1280, 3) and rgb.dtype == np.uint8 and depth.shape == rgb.shape[:2]
          and np.isfinite(depth).all() and abs(f-640/np.tan(np.deg2rad(35))) < 1e-9,
          'invalid passive frame')
    marker = camera.parent.read(camera.parent.reader_for(fk, f, far), rgb, depth)
    solution, _, _ = live.reader._solve_work(rgb, depth, focal=f, far=far, sigma=0., prefix_mm=0, goal_mm=9)
    known = solution is not None and 3 in solution[3]
    visible = marker['valid'] and known
    result = dict(marker=marker['valid'], reason=marker.get('reason'),
                  proximal_px=int(colors._mask(rgb.astype(float), colors.MARKER_PROX_RGB).sum()),
                  chart=solution is not None, protected=known, visible=visible, passed=visible)
    if not visible or stage == 'closed':
        return result
    R, t = z['cam_R'], z['cam_t']
    frame = SimpleNamespace(R=R, t=t, tip=R@marker['tip']+t, jaw=R@marker['jaw_axis'],
                            hinge=R@marker['opening_axis'], tick=1)
    p = camera.parent.work_pose(frame, solution[0], 0)
    test = live.fresh_check(z, dict(tip=p.tip, axis=p.chart.direction, jaw=p.jaw, hinge=p.hinge), fk)
    ok = bool(aligned(p, .0015))
    result.update(**test, aligned=ok, passed=bool(ok and test['blade_deg'] <= 5 and test['room_mm'] >= 0))
    return result


def first_hit(origin, direction, vertices, faces):
    """Nearest positive depth along a camera ray (unit camera Z, two-sided triangles)."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    ab, ac, delta = b-a, c-a, origin-a
    h = np.cross(direction, ac)
    dot = lambda one, two: np.sum(one*two, axis=-1)
    det = dot(ab, h)
    inv = np.divide(1., det, where=np.abs(det) > 1e-16, out=np.zeros_like(det))
    u = dot(delta, h)*inv
    q = np.cross(delta, ab)
    v, depth = dot(direction, q)*inv, dot(ac, q)*inv
    mask = (depth > 0) & (u >= 0) & (v >= 0) & (u+v <= 1)
    return float(depth[mask].min()) if mask.any() else None


def blocker(z, fk, meshes):
    R, t, f = z['cam_R'], z['cam_t'], float(z['focal'])
    pose = fk.pose(z['q'])
    centre = pose[:, 3]+pose[:, :3]@fk.tip_R.T@(np.array(colors.MARKER_PROX_OFF)-fk.tip_Y)
    pt = R.T@(centre-t)
    uv = np.array([639.5, 479.5])-f*pt[:2]/pt[2]
    x, y = np.rint(uv).astype(int)
    check(0 <= x < 1280 and 0 <= y < 960, 'marker outside reference image')
    direction = R@np.array([(639.5-x)/f, (479.5-y)/f, 1.])
    observed = float(z['depth'][y, x])
    hits = []
    for name in meshes.files:
        if not name.endswith('_tri'):
            distance = first_hit(t, direction, meshes[name], meshes[name+'_tri'])
            if distance is not None:
                hits.append((distance, name))
    distance, name = min(hits, default=(None, None))
    residual = abs(distance-observed)*1000 if distance is not None else None
    return dict(uv=[int(x), int(y)], observed_mm=observed*1000, predicted_center_mm=float(pt[2]*1000),
                closest=name, residual_mm=residual, consistent=bool(residual is not None and residual < .05
                and distance < pt[2]-colors.MARKER_RADIUS))


def choose(poses, cases):
    check(len(cases) == 2 and {c['name'] for c in cases} == {'nominal', 'fresh_h_plus'}, 'incomplete screen')
    eligible, visible = [], []
    for i, p in enumerate(poses):
        items = [case['views'][stage][i] for case in cases for stage in ('closed', 'open')]
        if not all(item['visible'] for item in items):
            continue
        visible.append(i)
        if all(item['passed'] for item in items):
            margin = min(c['views']['open'][i]['room_mm'] for c in cases)
            yaw, pitch, _ = p['target']
            eligible.append((-margin, (yaw-3)**2+pitch**2, i))
    return dict(visible=visible, eligible=[e[-1] for e in sorted(eligible)],
                selected=min(eligible)[-1] if eligible else None)

def score(folder, batch, prior, fk):
    pin = optics.digest(batch)
    r = base.load(folder/'result.json')
    d = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    check(r['stage_id'] == batch['stage'] and r['mode'] == 'fixed'
          and r['batch_sha256'] == d['registration_sha256'] == pin
          and d['slot'] == folder.name == prior['name'] and r['outcome'] == 'rejected'
          and r['dedicated']['ports_free'] and r['dedicated']['exited'], 'unregistered experiment')
    passive = d.pop('passive')
    d['registration_sha256'] = base.load(run.PRIOR)['registration_sha256']
    check(optics.digest(d) == prior['run_sha256'] and not d['closures']
          and not r['tissue']['cut_events'] and not r['tissue']['torn']
          and all(a['max_drift_m'] <= .0005 and not a['failures'] and not a['collision_blocks']
                  for a in r['rcm']), 'original pilot or motion changed')
    check(base.load(optics.verify(folder/'uncut.json', d['uncut_sha256'])) ==
          base.load(optics.verify(folder/'final.json', r['final_sha256'])), 'unexpected damage')
    history = audit.supports(folder, r, d, batch, prior['final'])
    check(history == prior['support'], 'different support')
    views, obstruction = {}, None
    for key, stage in run.STAGES.items():
        info = passive[stage]
        check(len(info['frames']) == len(batch['poses']), 'missing passive image')
        with camera.file_for(folder, key, d['captures'][key]) as ref:
            with camera.file_for(folder, key, d['scoring_sidecars'][key], True) as side:
                check(info['time_s'] == side['simulation_time_s'].item() and np.array_equal(ref['q'], info['q'])
                      and side['frame_sha256'].item() == d['captures'][key]['sha256'], 'unbound snapshot')
            views[stage] = []
            for i, (pose, digest) in enumerate(zip(batch['poses'], info['frames'], strict=True)):
                with np.load(optics.verify(folder/stage/f'{i:02d}.npz', digest), allow_pickle=False) as z:
                    check(np.allclose(np.column_stack((z['cam_R'], z['cam_t'])), pose['matrix'],
                                      atol=1e-7, rtol=0) and np.array_equal(z['q'], ref['q'])
                          and float(z['far']) == float(ref['far']), 'incorrect camera pose')
                    if i == 0:
                        check(all(np.array_equal(z[k], ref[k]) for k in ref.files), 'camera copy changed image')
                    views[stage].append(assess(z, fk, stage))
            if stage == 'open':
                with np.load(optics.verify(folder/stage/'meshes.npz', info['mesh_sha256']), allow_pickle=False) as meshes:
                    obstruction = blocker(ref, fk, meshes)
        print(folder.name, stage, 'valid markers', sum(v['marker'] for v in views[stage]), flush=True)
    return dict(name=folder.name, run_sha256=r['run_sha256'], result_sha256=base.sha256(folder/'result.json'),
                support=history, unchanged_primary=True, closures=d['closures'], obstruction=obstruction,
                views=views)


def verify(root):
    batch = run.registration()
    check(base.sha256(root/'registration.json') == optics.digest(batch) and
          base.load(root/'outcomes.json') == dict.fromkeys(batch['cases'], 'rejected'), 'missing screen')
    fk = camera.model()
    rows = [score(root/r['name'], batch, r, fk) for r in base.load(run.PRIOR)['cases']]
    decision = choose(batch['poses'], rows)
    return dict(id=batch['stage'], registration_sha256=optics.digest(batch),
                verifier_sha256=base.sha256(Path(__file__)), targets=[p['target'] for p in batch['poses']],
                cases=rows, **decision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, report)
    print('eligible', report['eligible'], 'selected', report['selected'])
