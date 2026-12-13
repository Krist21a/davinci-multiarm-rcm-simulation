"""Repeat the pose screen over both traction modes using the last pre-closure frames."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from phase3_late_alignment import ROOT, align, base, blade, camera, check, first, optics, preview

SPEC = ROOT/'config/task/phase3_reserve_third_v3.json'


def inputs(root, spec):
    batch = base.load(optics.verify(root/'registration.json', spec['registration_sha256']))
    for mode, cases in spec['result_sha256'].items():
        for name, sha in cases.items():
            folder = root/mode/name
            r = base.load(optics.verify(folder/'result.json', sha))
            d = base.load(optics.verify(folder/'run.json', r['run_sha256']))
            check(r['batch_sha256'] == optics.digest(dict(batch, mode=mode))
                  and r['scenario'] == name and r['mode'] == mode and d['closures'] == 3
                  and r['outcome'] == 'rejected' and r['dedicated']['ports_free'], 'unbound input')
            yield folder, mode, d


def plan(folder, data, spec, fk):
    caps = data['captures']
    a, b = '012_work', '013_work'
    check(caps[a]['closed'] and not caps[b]['closed'] and data['clearances'][4]['tick'] == 12
          and caps[a]['work_prefix'] == caps[b]['work_prefix'] == 5 and data['receipts']['010_review'][
              'prefix'] == 5, 'wrong work frames')
    with camera.file_for(folder, a, caps[a]) as f:
        raw = {k: f[k] for k in f.files}
    observation = align.observe(raw, fk, 5)
    candidates = []
    with patch.object(align, 'observe', return_value=observation):
        amount = align.amount_from_frame(raw, fk, 5, data['clearances'][4]['allowed_m'])
        for angle in spec['angles_deg']:
            for fraction in spec['fractions']:
                record = dict(angle_deg=angle, fraction=fraction, exact=False, passed_shifts=0)
                try:
                    q, info = align.plan(raw, fk, np.asarray(data['tool_limits']), 5, amount, angle, fraction)
                    record.update(q=q.tolist(), **info)
                except ValueError as exc:
                    record['error'] = str(exc)
                candidates.append(record)
    with camera.file_for(folder, b, data['scoring_sidecars'][b], True) as s:
        check(s['frame_sha256'].item() == caps[b]['sha256'] and not s['closed'].item(), 'wrong open frame')
        xyz = s['nodes_world']
    with camera.file_for(folder, '010_review', data['review_sidecars']['010_review'], True) as f:
        topology = f['edges']
    check(blade.exact(topology, 5), 'wrong initial topology')
    baseline = base.DamageBaseline(base.load(optics.verify(folder/'uncut.json', data['uncut_sha256'])))
    return candidates, (xyz, topology, baseline)


def screen(root, out):
    spec = base.load(SPEC)
    batch = base.load(optics.verify(root/'registration.json', spec['registration_sha256']))
    files = (SPEC, Path(__file__), Path(align.__file__), Path(blade.__file__), Path(first.sweep.__file__),
             first.sweep.TISSUE)
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    rows, scenes, passed = [], [], []
    with preview.trial.calibration(batch['center_m']):
        for folder, mode, data in inputs(root, spec):
            commands, scene = plan(folder, data, spec, fk)
            rows.append(dict(name=folder.name, mode=mode, candidates=commands))
            scenes.append(scene)
    check(len(rows) == 4 and spec['tolerance_mm'] == .0125, 'missing scenes')
    for group in zip(*(r['candidates'] for r in rows), strict=True):
        for c, (xyz, topology, baseline) in zip(group, scenes, strict=True):
            if 'q' in c:
                pred = blade.sweep(runtime, fk, fk.pose(np.asarray(c['q'])), xyz, topology)
                c.update(nominal=blade.exact(pred, 7), predicted=blade.describe(pred, baseline))
        if not all(c.get('nominal') for c in group):
            continue
        for c, (xyz, topology, baseline) in zip(group, scenes, strict=True):
            pose = fk.pose(np.asarray(c['q']))
            for axis in (1, -1, 2, -2, 3, -3):
                shifted = pose.copy()
                shifted[:, 3] += np.sign(axis)*pose[:, abs(axis)-1]*spec['tolerance_mm']*.001
                result = blade.sweep(runtime, fk, shifted, xyz, topology)
                if not blade.exact(result, 7):
                    c['first_failure'] = dict(axis=axis, damage=blade.describe(result, baseline))
                    break
                c['passed_shifts'] += 1
            if c['passed_shifts'] < 6:
                break
        else:
            passed.append([group[0]['angle_deg'], group[0]['fraction']])
            for c in group:
                c['exact'] = True
            print('common', passed[-1], flush=True)
    base.write(out/'summary.json', dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'),
               cases=rows[:2], feedback=rows[2:], passing=passed, selected=passed[0] if passed else None))
    print('passing', passed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    screen(args.root, args.out)
