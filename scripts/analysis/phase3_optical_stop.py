"""Screen one early stopping rule offline on v3. No simulator or live commands."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

import phase3_first_sweep as sweep
from phase3_first_sweep import ROOT, LuaRuntime, audit, base, camera, check, cut, optics, write
import m5_v3_perception_v11 as reader

SPEC = ROOT/'config/task/phase3_optical_stop_v1.json'


def plan(frame, fk, limits):
    """The estimator has no access to nodes, actual damage or the subsequent open image."""
    rgb, z, focal, far = frame['rgb'], frame['depth'], float(frame['focal']), float(frame['far'])
    view, t, q = frame['cam_R'], frame['cam_t'], frame['q']
    marker = camera.parent.read(camera.parent.reader_for(fk, focal, far), rgb, z)
    solution, _, _ = reader._solve_work(rgb, z, focal=focal, far=far, sigma=0., prefix_mm=0, goal_mm=9)
    check(marker['valid'] and solution is not None, 'missing marker or primary chart')
    g, _, _, checked = solution
    check(3 in checked, 'missing protected row')
    axis = view@g.direction
    tip = view@marker['tip']+t
    jaw = camera.parent.v7.unit(view@marker['jaw_axis'])
    q_rotated, _ = sweep.aligned(fk, q, limits)
    rotation = fk.pose(q_rotated)[:, :3]
    bound = max(camera.parent.v7.sweep_projection(rotation@p, rotation@h, np.zeros(3), axis)
                for p, h in fk.blade_local())
    room = min(float((view@p+t-tip)@axis)-optics.optics.pixel_reserve(replace(g, limit=p), focal)
               for p in checked[3])
    check(float(jaw@axis) > 0, 'reversed working direction')
    available = room-bound-.0003-camera.LIMIT*.001-.00015
    advance = min(.003, available/(jaw@axis), float((view@g.aim+t-tip)@axis)/(jaw@axis))
    check(.0002 <= advance <= .003, 'no guarded advance')
    aim = fk.pose(q)[:, 3]+advance*jaw
    answer = cut.grip.tool_pose.solve(fk.pose, q, limits, aim, rotation[:, 2], rotation[:, 0],
                                      yaw_col=0, tol_p=1e-6, tol_axis=.0001)
    target = answer['q']
    check(answer['converged'] and np.max(np.abs(target[:2])) <= 3
          and np.all((limits[0] <= target) & (target <= limits[1]))
          and np.linalg.norm(fk.pose(target)[:, 3]-aim) <= 1e-6, 'endpoint IK refused')
    return target, dict(advance_mm=float(advance*1000), room_mm=room*1000, projection_mm=bound*1000)


def score(folder, row, fk, runtime):
    data = base.load(optics.verify(folder/'run.json', row['run_sha256']))
    closed = data['captures']['004_work']
    check(closed['closed'] and closed['work_prefix'] == 0 and not data['captures']['005_work']['closed'],
          'invalid work pair')
    result = dict(name=row['name'], mode=row['mode'], image_sha256=closed['sha256'], run_sha256=row['run_sha256'])
    with camera.file_for(folder, '004_work', closed) as frame:
        try:
            target, estimate = plan(frame, fk, np.asarray(data['tool_limits']))
        except ValueError as exc:
            return dict(result, refusal=str(exc), exact_three=False)
    # Only scoring below this point. A replay mismatch invalidates the analysis.
    record = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    with camera.file_for(folder, '005_work', data['scoring_sidecars']['005_work'], True) as side:
        xyz, actual = side['nodes_world'], side['q']
        check(side['simulation_time_s'].item() == record['tissue']['cut_events'][0]['t'], 'unbound snapshot')
    with np.load(optics.verify(folder/'support.npz', record['support_sha256']), allow_pickle=False) as z:
        u, v = z['u'], z['v']
    uncut = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    original = sweep.sweep(runtime, fk, fk.pose(actual), xyz, uncut)
    check(np.array_equal(original, base.load(optics.verify(folder/'final.json', record['final_sha256']))),
          'reference replay mismatch')
    _, candidate = sweep.evaluate(runtime, fk, fk.pose(target), xyz, uncut, u, v)
    return dict(result, **estimate, **candidate)


def verify(root, out):
    spec = base.load(SPEC)
    check(base.sha256(root/'registration.json') == spec['source_registration_sha256']
          and base.sha256(sweep.TISSUE) == base.load(sweep.SPEC)['tissue_sha256'], 'unexpected source')
    out.mkdir(parents=True, exist_ok=False)
    files = (SPEC, Path(__file__), Path(audit.__file__), Path(sweep.__file__), Path(reader.__file__), sweep.TISSUE)
    write(out/'registration.json', dict(plan=spec, sources={p.name: base.sha256(p) for p in files}))
    history = audit.verify(root)
    fk, runtime = camera.model(), LuaRuntime()
    cases = [score(root/r['mode']/r['name'], r, fk, runtime) for r in history['cases']]
    result = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'), cases=cases,
                  distinct_images=len({c['image_sha256'] for c in cases}),
                  exact_three=sum(r['exact_three'] for r in cases))
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.out)
    print(result['id'], 'exact first cuts', result['exact_three'], 'of', len(result['cases']))
