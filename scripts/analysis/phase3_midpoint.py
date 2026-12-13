"""Check a single midpoint correction under the v3 optical and mechanical limits."""
import argparse
from pathlib import Path

import numpy as np

import phase3_guarded_stop as guard
from phase3_guarded_stop import ROOT, LuaRuntime, audit, base, camera, check, cut, optics, reader, sweep, write

SPEC = ROOT/'config/task/phase3_midpoint_v1.json'


def centered(frame, fk, limits):
    q, info = guard.bisect(frame, fk, limits)
    view, t = frame['cam_R'], frame['cam_t']
    g, route = camera.parent.observe(frame['rgb'], frame['depth'], float(frame['focal']), float(frame['far']), 0., 0)
    check(g is not None and route == 'primary', 'missing primary work pose')
    direction, lateral = view@g.direction, view@g.opening
    pose, start = fk.pose(q), fk.pose(frame['q'])[:, 3]
    pivot = fk.blade_local()[0][0]
    line = -pose[:, :3]@pivot
    check(line@direction > 0 and abs(lateral@direction) < 1e-6, 'invalid chart axes')
    shift = float(.0015*(line@lateral)/(line@direction))
    original = pose[:, 3]-start
    advance = original+shift*lateral
    advance *= min(1., .003/np.linalg.norm(advance))
    check(0 < advance@direction <= original@direction+1e-10, 'increased forward advance')
    answer = cut.grip.tool_pose.solve(fk.pose, q, limits, start+advance, pose[:, 2], pose[:, 0],
                                      yaw_col=0, tol_p=1e-6, tol_axis=.0001)
    target = answer['q']
    result = fk.pose(target)
    measured = result[:, 3]-start
    check(answer['converged'] and np.max(np.abs(target[:2])) <= 3
          and np.all((limits[0] <= target) & (target <= limits[1]))
          and np.linalg.norm(measured-advance) <= 1e-6
          and .0002 <= np.linalg.norm(measured) <= .003
          and measured@direction <= original@direction+1e-6, 'midpoint pose refused')
    return target, dict(shift_mm=shift*1000, advance_mm=float(1000*np.linalg.norm(measured)),
                        bisector=guard.alignment(result, pivot, g, view, t))


def verify(root, previous, out):
    spec = base.load(SPEC)
    check(base.sha256(root/'registration.json') == spec['source_registration_sha256']
          and base.sha256(previous) == spec['previous_sha256'] and base.load(previous)['qualified'] == 0
          and base.sha256(sweep.TISSUE) == base.load(sweep.SPEC)['tissue_sha256'], 'unexpected source')
    out.mkdir(parents=True, exist_ok=False)
    files = (SPEC, Path(__file__), Path(guard.__file__), Path(guard.prior.__file__), Path(audit.__file__),
             Path(sweep.__file__), Path(reader.__file__), sweep.TISSUE)
    write(out/'registration.json', dict(plan=spec, sources={p.name: base.sha256(p) for p in files}))
    history = audit.verify(root)
    fk, runtime = camera.model(), LuaRuntime()
    cases = []
    for row in history['cases']:
        folder = root/row['mode']/row['name']
        data = base.load(optics.verify(folder/'run.json', row['run_sha256']))
        meta = data['captures']['004_work']
        result = dict(name=row['name'], mode=row['mode'], image_sha256=meta['sha256'], run_sha256=row['run_sha256'])
        check(meta['closed'] and meta['work_prefix'] == 0, 'wrong planning frame')
        with camera.file_for(folder, '004_work', meta) as frame:
            try:
                target, estimate = centered(frame, fk, np.asarray(data['tool_limits']))
            except ValueError as exc:
                cases.append(dict(result, qualified=False, refusal=str(exc)))
                continue
        record = base.load(optics.verify(folder/'result.json', row['result_sha256']))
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
        cases.append(dict(result, **estimate, **candidate,
                          qualified=estimate['bisector']['admissible'] and candidate['exact_three']))
    summary = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'), cases=cases,
                   distinct_images=len({c['image_sha256'] for c in cases}), qualified=sum(r['qualified'] for r in cases))
    write(out/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.previous, args.out)
    print(result['id'], 'guarded first cuts', result['qualified'], 'of', len(result['cases']))
