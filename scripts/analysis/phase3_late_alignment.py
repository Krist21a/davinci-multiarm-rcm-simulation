"""Screen a common optical blade pose on archived open rehearsals, before any new cut."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
from run_phase3_five_rows_v2 import ROOT, align, base, check, optics, preview
from phase3_series_alignment import blade, camera, first


def score(folder, ref, prefix, spec, fk, runtime):
    r = base.load(optics.verify(folder/'result.json', ref['result_sha256']))
    d = base.load(optics.verify(folder/'run.json', ref['run_sha256']))
    final = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    baseline = base.DamageBaseline(base.load(optics.verify(folder/'uncut.json', d['uncut_sha256'])))
    if prefix == 3:
        before, after = '008_work', '009_work'
        with camera.file_for(folder, '006_review', d['review_sidecars']['006_review'], True) as s:
            topology = s['edges']
        check(d['closures'] == 2 and ref['events'][0]['exact'] and ref['progress'][:2] == [0, 3],
              'unconfirmed first bite')
    else:
        topology = final
        before, after = list(d['captures'])[-2:]
        check(r['error'] == spec['stop'] and d['closures'] == (prefix-1)//2, 'incorrect stop')
    m, n = d['captures'][before], d['captures'][after]
    check(blade.exact(topology, prefix) and m['closed'] and not n['closed']
          and m['work_prefix'] == n['work_prefix'] == prefix
          and d['clearances'][prefix-1]['tick'] == m['tick'] and d['clearances'][prefix]['tick'] == n['tick'],
          'not the registered rehearsal')
    with camera.file_for(folder, before, m) as f:
        raw = {k: f[k] for k in f.files}
    amount = align.amount_from_frame(raw, fk, prefix, d['clearances'][prefix-1]['allowed_m'])
    candidates = []
    for angle in spec['angles_deg']:
        for fraction in spec['fractions']:
            try:
                q, info = align.plan(raw, fk, np.asarray(d['tool_limits']), prefix, amount, angle, fraction)
                candidates.append(dict(q=q.tolist(), **info))
            except ValueError as exc:
                candidates.append(dict(angle_deg=angle, fraction=fraction, error=str(exc)))
    with camera.file_for(folder, after, d['scoring_sidecars'][after], True) as s:
        check(s['frame_sha256'].item() == n['sha256'] and not s['closed'].item(), 'wrong open geometry')
        xyz = s['nodes_world']
    for c in candidates:
        c['exact'] = False
        if 'q' in c:
            pose = fk.pose(np.asarray(c['q']))
            pred = blade.sweep(runtime, fk, pose, xyz, topology)
            c.update(predicted=blade.describe(pred, baseline), nominal=blade.exact(pred, prefix+2))
            if c['nominal']:
                for axis in (1, -1, 2, -2, 3, -3):
                    shifted = pose.copy()
                    shifted[:, 3] += np.sign(axis)*pose[:, abs(axis)-1]*spec['tolerance_mm']*.001
                    test = blade.sweep(runtime, fk, shifted, xyz, topology)
                    if not blade.exact(test, prefix+2):
                        c['first_failure'] = dict(axis=axis, damage=blade.describe(test, baseline))
                        break
                else:
                    c['exact'] = True
    return dict(name=folder.name, before=before, after=after, amount_mm=amount*1000,
                widths_mm=(1000*np.linalg.norm(xyz[:, 11]-xyz[:, 12], axis=1)).tolist(), candidates=candidates)


def screen(root, path, out):
    spec = base.load(path)
    prior = ROOT/spec['prior']
    previous = base.load(optics.verify(prior, spec['prior_sha256']))
    batch = base.load(optics.verify(root/'registration.json', previous['registration_sha256']))
    check(spec['prefix'] in (3, 5, 7) and [c['name'] for c in previous['cases']] == list(batch['cases'])
          and len(batch['cases']) == 2 and (spec['prefix'] == 3 or previous['confirmed'] == 2)
          and spec['tolerance_mm'] == .0125, 'not a matched screen')
    files = path.resolve(), prior, Path(__file__), Path(align.__file__), Path(blade.__file__),
    files += Path(first.sweep.__file__), first.sweep.TISSUE
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    scores = []
    with preview.trial.calibration(batch['center_m']):
        for case in previous['cases']:
            item = score(root/case['name'], case, spec['prefix'], spec, fk, runtime)
            print(case['name'], [sum(c['exact'] for c in item['candidates']), len(item['candidates'])], flush=True)
            scores.append(item)
    accepted = [[a['angle_deg'], a['fraction']] for a, b in zip(*(s['candidates'] for s in scores), strict=True)
                if a['exact'] and b['exact']]
    doc = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'),
               cases=scores, passing=accepted, selected=accepted[0] if accepted else None)
    base.write(out/'summary.json', doc)
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print('passing', screen(args.root, args.protocol, args.out)['passing'])
