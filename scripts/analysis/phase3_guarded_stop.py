"""Screen a single hinge bisector under the existing optical alignment guard."""
import argparse
from pathlib import Path

import numpy as np

import phase3_optical_stop as prior
from phase3_optical_stop import ROOT, LuaRuntime, audit, base, camera, check, cut, optics, reader, replace, sweep, write

SPEC = ROOT/'config/task/phase3_guarded_stop_v1.json'


def alignment(pose, pivot, chart, view, origin):
    direction, hinge = view@chart.direction, view@chart.opening
    x, z = pose[:, 0], pose[:, 2]
    blade = -pose[:, :3]@pivot/np.linalg.norm(pivot)
    cosines = [z@direction, abs(x@hinge), blade@direction]
    errors = np.rad2deg(np.arccos(np.clip(cosines, -1., 1.)))
    distance = float(np.linalg.norm(np.cross(view@chart.front+origin-pose[:, 3], z)))
    return dict(shaft_deg=float(errors[0]), hinge_deg=float(errors[1]), blade_deg=float(errors[2]),
                lateral_mm=distance*1000, admissible=bool(max(errors) <= 5. and distance <= .0015))


def bisect(frame, fk, limits):
    focal, far = float(frame['focal']), float(frame['far'])
    view, t, q = frame['cam_R'], frame['cam_t'], frame['q']
    marker = camera.parent.read(camera.parent.reader_for(fk, focal, far), frame['rgb'], frame['depth'])
    sol, _, _ = reader._solve_work(frame['rgb'], frame['depth'], focal=focal, far=far,
                                    sigma=0., prefix_mm=0, goal_mm=9)
    check(marker['valid'] and sol is not None and 3 in sol[3], 'unobservable protected row')
    g, _, _, points = sol
    tip = view@marker['tip']+t
    jaw = camera.parent.v7.unit(view@marker['jaw_axis'])
    axis = view@g.direction
    pivot = fk.blade_local()[0][0]
    angle = .5*np.arctan2(pivot[0], -pivot[2])
    s, c = np.sin(angle), np.cos(angle)
    pose = fk.pose(q)
    rotation = pose[:, :3]@np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    bound = max(camera.parent.v7.sweep_projection(rotation@p, rotation@h, np.zeros(3), axis)
                for p, h in fk.blade_local())
    available = min(float((view@p+t-tip)@axis)-optics.optics.pixel_reserve(replace(g, limit=p), focal)
                    for p in points[3])-bound-.0003-camera.LIMIT*.001-.00015
    check(float(jaw@axis) > 0, 'reversed working direction')
    advance = min(.003, available/(jaw@axis), float((view@g.aim+t-tip)@axis)/(jaw@axis))
    check(.0002 <= advance <= .003, 'no guarded advance')
    aim = pose[:, 3]+advance*jaw
    answer = cut.grip.tool_pose.solve(fk.pose, q, limits, aim, rotation[:, 2], rotation[:, 0],
                                      yaw_col=0, tol_p=1e-6, tol_axis=.0001)
    target = answer['q']
    check(answer['converged'] and np.max(np.abs(target[:2])) <= 3
          and np.all((limits[0] <= target) & (target <= limits[1]))
          and np.linalg.norm(fk.pose(target)[:, 3]-aim) <= 1e-6, 'endpoint IK refused')
    full, _ = prior.plan(frame, fk, limits)
    return target, dict(advance_mm=float(1000*advance), full=alignment(fk.pose(full), pivot, g, view, t),
                        bisector=alignment(fk.pose(target), pivot, g, view, t))


def score(folder, row, fk, runtime):
    data = base.load(optics.verify(folder/'run.json', row['run_sha256']))
    record = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    meta = data['captures']['004_work']
    result = dict(name=row['name'], mode=row['mode'], image_sha256=meta['sha256'], run_sha256=row['run_sha256'])
    check(meta['closed'] and meta['work_prefix'] == 0, 'wrong planning frame')
    with camera.file_for(folder, '004_work', meta) as frame:
        try:
            target, estimate = bisect(frame, fk, np.asarray(data['tool_limits']))
        except ValueError as exc:
            return dict(result, refusal=str(exc), qualified=False)
    with camera.file_for(folder, '005_work', data['scoring_sidecars']['005_work'], True) as side:
        xyz, actual = side['nodes_world'], side['q']
        check(side['simulation_time_s'].item() == record['tissue']['cut_events'][0]['t'], 'unbound snapshot')
    with np.load(optics.verify(folder/'support.npz', record['support_sha256']), allow_pickle=False) as z:
        u, v = z['u'], z['v']
    uncut = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    edges = sweep.sweep(runtime, fk, fk.pose(actual), xyz, uncut)
    check(np.array_equal(edges, base.load(optics.verify(folder/'final.json', record['final_sha256']))),
          'reference replay mismatch')
    _, candidate = sweep.evaluate(runtime, fk, fk.pose(target), xyz, uncut, u, v)
    return dict(result, **estimate, **candidate,
                qualified=estimate['bisector']['admissible'] and candidate['exact_three'])


def verify(root, out):
    spec = base.load(SPEC)
    check(base.sha256(root/'registration.json') == spec['source_registration_sha256']
          and base.sha256(sweep.TISSUE) == base.load(sweep.SPEC)['tissue_sha256'], 'unexpected source')
    out.mkdir(parents=True, exist_ok=False)
    files = (SPEC, Path(__file__), Path(prior.__file__), Path(audit.__file__), Path(sweep.__file__),
             Path(reader.__file__), sweep.TISSUE)
    write(out/'registration.json', dict(plan=spec, sources={p.name: base.sha256(p) for p in files}))
    history = audit.verify(root)
    fk, runtime = camera.model(), LuaRuntime()
    cases = [score(root/r['mode']/r['name'], r, fk, runtime) for r in history['cases']]
    result = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'), cases=cases,
                  distinct_images=len({c['image_sha256'] for c in cases}),
                  qualified=sum(r['qualified'] for r in cases))
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.out)
    print(result['id'], 'guarded first cuts', result['qualified'], 'of', len(result['cases']))
