"""Bounded optical advance for a blade whose TCP and jaw shaft are not collinear."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_second_preview as preview
from run_phase3_second_preview import ROOT, base, check, optics, trial, live
from verify_phase3_second_preview import camera, first, blade

SPEC = ROOT/'config/task/phase3_series_alignment_v1.json'
PRIOR = ROOT/'validation/task/phase3_second_preview_v1/summary.json'
unit = camera.parent.v7.unit


def observe(frame, fk, prefix):
    rgb, depth = frame['rgb'], frame['depth']
    focal, far = float(frame['focal']), float(frame['far'])
    marker = camera.parent.read(camera.parent.reader_for(fk, focal, far), rgb, depth)
    chart, route = camera.parent.observe(rgb, depth, focal, far, 0., prefix)
    check(marker['valid'] and chart is not None, 'missing camera evidence')
    R, t = frame['cam_R'], frame['cam_t']
    tip = R@marker['tip']+t
    direction, lateral = unit(R@chart.direction), unit(R@chart.opening)
    jaw, hinge = unit(R@marker['jaw_axis']), unit(R@marker['opening_axis'])
    check(abs(lateral@direction) < 1e-6 and jaw@direction > 0, 'invalid chart')
    return chart, route, R, t, tip, direction, lateral, jaw, hinge


def bound(fk, rot, direction):
    return max(camera.parent.v7.sweep_projection(rot@p, unit(rot@h), np.zeros(3), direction)
               for p, h in fk.blade_local())


def plan(frame, fk, limits, prefix, amount, angle_deg, fraction):
    chart, route, view, t, tip, axis, lateral, jaw, hinge = observe(frame, fk, prefix)
    pivot = fk.blade_local()[0][0]
    q = frame['q']
    pose = fk.pose(q)
    check(.0002 <= amount <= .002 and float(jaw@axis) > .99, 'advance outside optical envelope')
    sign = 1 if pose[:, 0]@lateral > 0 else -1
    x = sign*lateral
    s, c = np.sin(np.deg2rad(angle_deg)), np.cos(np.deg2rad(angle_deg))
    rotation = np.column_stack((c*x-s*axis, np.cross(axis, x), s*x+c*axis))
    line = -rotation@pivot
    check(line@axis > 0, 'reversed blade')
    target = min(prefix+2, 9)
    offset = float(fraction*.001*target*(line@lateral)/(line@axis))
    # Recenter in the measured optical chart, without using an actual material point.
    original = amount*jaw
    shift = offset+float((view@chart.front+t-tip-original)@lateral)
    advance = original+shift*lateral
    advance *= min(1., amount/np.linalg.norm(advance))
    check(.0002 <= advance@axis <= original@axis+1e-10, 'increased forward reach')
    desired = pose[:, 3]+advance
    answer = live.cut.grip.tool_pose.solve(fk.pose, q, limits, desired, rotation[:, 2], rotation[:, 0],
                                           yaw_col=0, tol_p=1e-6, tol_axis=.0001)
    goal = answer['q']
    final = fk.pose(goal)
    fit = live.midpoint.guard.alignment(final, pivot, chart, view, t)
    check(answer['converged'] and np.max(np.abs(goal[:2])) <= 3 and fit['admissible']
          and np.all((limits[0] <= goal) & (goal <= limits[1]))
          and np.linalg.norm(final[:, 3]-desired) <= 1e-6
          and np.linalg.norm(final[:, 3]-pose[:, 3]) <= amount+1e-6, 'invalid bounded advance')
    room = float((view@chart.limit+t-tip)@axis)-bound(fk, final[:, :3], axis)-.0003-camera.LIMIT*.001
    if prefix >= 6:
        room -= optics.optics.pixel_reserve(chart, float(frame['focal']))
    check(room-advance@axis >= .00015-1e-10, 'rotated sweep reserve')
    return goal, dict(angle_deg=angle_deg, fraction=fraction, offset_mm=1000*offset,
                      shift_mm=1000*shift, advance_mm=1000*float(np.linalg.norm(advance)),
                      room_mm=1000*float(room-advance@axis), alignment=fit, route=route)


def amount_from_frame(frame, fk, prefix, allowed):
    chart, _, view, t, tip, axis, _, jaw, _ = observe(frame, fk, prefix)
    return min(.002, .001*(9-prefix), float((view@chart.aim+t-tip)@axis)/(jaw@axis), allowed-.00015)


def screen(root, out):
    spec = base.load(SPEC)
    previous = base.load(optics.verify(PRIOR, spec['preview_sha256']))
    batch, _ = preview.registration()
    check(previous['qualified'] == 0 and previous['registration_sha256'] == optics.digest(batch)
          == base.sha256(root/'registration.json'), 'preview binding')
    files = SPEC, PRIOR, Path(__file__), Path(blade.__file__), Path(first.sweep.__file__), first.sweep.TISSUE
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    scores = []
    with trial.calibration(batch['center_m']):
        for ref in previous['cases']:
            folder = root/ref['name']
            r = base.load(optics.verify(folder/'result.json', ref['result_sha256']))
            d = base.load(optics.verify(folder/'run.json', ref['run_sha256']))
            before = base.load(optics.verify(folder/'final.json', r['final_sha256']))
            baseline = base.DamageBaseline(base.load(optics.verify(folder/'uncut.json', d['uncut_sha256'])))
            check(blade.exact(before, 3) and d['captures']['008_work']['closed']
                  and d['captures']['008_work']['work_prefix'] == 3 and d['clearances'][2]['tick'] == 8,
                  'incorrect planning context')
            candidates = []
            with camera.file_for(folder, '008_work', d['captures']['008_work']) as f:
                raw = {k: f[k] for k in f.files}
            amount = amount_from_frame(raw, fk, 3, d['clearances'][2]['allowed_m'])
            for angle in spec['angles_deg']:
                for fraction in spec['fractions']:
                    try:
                        goal, record = plan(raw, fk, np.asarray(d['tool_limits']), 3, amount, angle, fraction)
                        candidates.append(dict(q=goal.tolist(), **record))
                    except ValueError as exc:
                        candidates.append(dict(angle_deg=angle, fraction=fraction, error=str(exc)))
            with camera.file_for(folder, '009_work', d['scoring_sidecars']['009_work'], True) as f:
                xyz = f['nodes_world']
            widths = 1000*np.linalg.norm(xyz[:, 11]-xyz[:, 12], axis=1)
            for c in candidates:
                c['exact'] = False
                if 'q' in c:
                    pose = fk.pose(np.asarray(c['q']))
                    pred = blade.sweep(runtime, fk, pose, xyz, before)
                    c.update(predicted=blade.describe(pred, baseline), exact=blade.exact(pred, 5))
            scores.append(dict(name=ref['name'], widths_mm=widths.tolist(), candidates=candidates))
    accepted = [(a['angle_deg'], a['fraction']) for a, b in zip(*(s['candidates'] for s in scores), strict=True)
                if a['exact'] and b['exact']]
    doc = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'),
               cases=scores, passing=accepted, selected=accepted[0] if accepted else None)
    base.write(out/'summary.json', doc)
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print('passing', screen(args.root, args.out)['passing'])
