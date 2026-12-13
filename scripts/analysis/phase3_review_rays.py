"""Static pixel-center test of sight lines into the third row of the first slit."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

import phase3_first_review as review
from verify_phase3_ecm_screen import base, camera, check, optics, run

ROOT = optics.ROOT
SPEC = ROOT/'config/task/phase3_review_rays_v1.json'
PRIOR = ROOT/'validation/task/phase3_first_review_v1/summary.json'
SIZE = np.array([2560, 1920])
FOCAL = 1280/np.tan(np.deg2rad(10))


def inside(points, triangle):
    """Test both windings. A degenerate triangle covers no pixel center."""
    a, b, c = triangle
    e, f = b-a, c-a
    area = e[0]*f[1]-e[1]*f[0]
    if abs(area) < 1e-12:
        return np.zeros(len(points), dtype=bool)
    dx, dy = (points-a).T
    u = (dx*f[1]-dy*f[0])/area
    v = (dy*e[0]-dx*e[1])/area
    return (u >= 0) & (v >= 0) & (u+v <= 1)


def topology():
    # Valid only for an exact three-row seam, checked on input. The two
    # missing triangles in each of the first three cells expose both banks.
    faces = []
    for j in range(13):
        for i in range(7, 16):
            if i == 11 and j < 3:
                continue
            k = 24*j+i
            for off in (0, 336):
                a = k+off
                faces.extend(((a, a+1, a+25), (a, a+25, a+24)))
    rim = [(i, i+1) for i in range(7, 16) if i != 11]+[(83, 84)]
    rim += [(24*j+i, 24*(j+1)+i) for j in range(3) for i in (11, 12)]
    rim += [(13*24+i, 13*24+i+1) for i in range(7, 16)]
    for a, b in rim:
        faces.extend(((a, a+336, b), (b, a+336, b+336)))
    return np.array(faces)


def project(vertices, matrix, triangles):
    pc = (vertices-matrix[:, 3])@matrix[:, :3]
    check(np.all(pc[:, 2] > 0), 'sheet behind camera')
    uv = SIZE*.5-.5-FOCAL*pc[:, :2]/pc[:, 2, None]
    bank = uv[:336].reshape(14, 24, 2)[:, 7:17]
    if np.any(bank < -.5) or np.any(bank >= SIZE-.5):
        return None
    footprint = uv[[59, 60, 84, 83]]
    lo, hi = np.floor(footprint.min(0)).astype(int), np.ceil(footprint.max(0)).astype(int)
    y, x = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    points = np.column_stack((x.ravel(), y.ravel()))
    use = inside(points, footprint[[0, 1, 2]]) | inside(points, footprint[[0, 2, 3]])
    points = points[use & (points >= 0).all(1) & (points < SIZE).all(1)]
    blockers = uv[triangles]
    near = (blockers.min(1) <= hi).all(1) & (blockers.max(1) >= lo).all(1)
    for face in blockers[near]:
        points = points[~inside(points, face)]
        if not len(points):
            break
    return len(points)


def geometry(folder, case, reference):
    meta = base.load(optics.verify(folder/'result.json', case['result_sha256']))
    d = base.load(optics.verify(folder/'run.json', case['run_sha256']))
    with camera.file_for(folder, '006_review', d['captures']['006_review']) as z:
        check(np.allclose(np.column_stack((z['cam_R'], z['cam_t'])), reference, atol=1e-7, rtol=0)
              and z['depth'].shape == tuple(SIZE[::-1]) and abs(float(z['focal'])-FOCAL) < 1e-7,
              'reference optics drift')
    table = base.load(optics.verify(folder/'final.json', meta['final_sha256']))
    lost = [sorted((a, b)) for a, b, alive in np.reshape(table, (-1, 3)) if not alive]
    check(sorted(lost) == sorted([k, k+d] for k in (11, 35, 59) for d in (1, 25)), 'not exact three')
    check(all(not 7 <= c['node'] % 24 <= 16 for arm in meta['monitor'][-1]['contacts'].values() for c in arm),
          'unexpected compressed bank')
    with np.load(optics.verify(folder/'support.npz', meta['support_sha256']), allow_pickle=False) as z:
        mid = z['nodes'][-1].reshape(-1, 3)
        normal = np.cross(z['u'], z['v'])
        offset = normal/np.linalg.norm(normal)*meta['grip']['layer_m']*.5
        return np.vstack((mid-offset, mid+offset))


def verify(root, out):
    spec = base.load(SPEC)
    optics.verify(PRIOR, spec['review_sha256'])
    evidence = base.load(optics.verify(review.PRIOR, base.load(review.SPEC)['first_cut_sha256']))
    poses = [spec['reference']]+[list(t) for t in product(spec['angles_deg'], spec['angles_deg'], spec['insertions_m'])]
    sources = (SPEC, PRIOR, review.PRIOR, Path(__file__), Path(run.__file__), run.RIG, run.PLAN)
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={p.name: base.sha256(p) for p in sources}))
    rig, home = run.rig(), base.load(run.PLAN)['camera_frame_world']
    cameras = [run.pose(target, rig, home) for target in poses]
    meshes = [geometry(root/c['name'], c, cameras[0]) for c in evidence['cases']]
    faces = topology()
    rows = [dict(target=t, pixels=[project(mesh, m, faces) for mesh in meshes]) for t, m in zip(poses, cameras)]
    valid = [r for r in rows if None not in r['pixels']]
    positive = [r for r in valid if min(r['pixels']) > 0]
    result = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'),
                  full_bank=len(valid), nonempty=len(positive), reference=rows[0],
                  best=max(positive, key=lambda r: min(r['pixels']), default=None), cases=rows)
    base.write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.root, args.out)
    print(result['reference'], result['full_bank'], result['nonempty'], result['best'])
