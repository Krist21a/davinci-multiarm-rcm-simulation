"""Post-run diagnostic of the whole fourth approach. No selection or controller changes."""
import argparse
from pathlib import Path

import numpy as np

import verify_bilateral_reserve_v1 as audit
import verify_bilateral_reserve_stress_v1 as stress
from verify_bilateral_reserve_v1 import read, require, run, sha


def trace(folder, case):
    require(sha(folder/'result.json') == case['result_sha256']
            and sha(folder/'support.npz') == case['support_sha256'], 'changed trajectory')
    d = read(folder/'result.json')
    if case['phase'] == 'preload':
        require(len(d['tracking']) == 128 and not d['moves'] and not d['events'], 'unexpected approach')
        return None
    active = [i for i, item in enumerate(d['monitor']) if item['stage'] == 'active']
    indices = active[355:374]
    require(len(indices) == 19 and np.all(np.diff(indices) == 1)
            and [f['phase'] for f in d['tracking'][355:374]] == ['review_7']+['align_9']*18,
            'incomplete approach')
    with np.load(folder/'support.npz', allow_pickle=False) as z:
        nodes, v = z['nodes'][indices], z['v']
        point = (nodes[:, 8, 11]+nodes[:, 9, 12])/2-.0001*v
    return np.linalg.norm(point-point[0], axis=1)*1000


def classify(case, drift):
    if case['phase'] == 'preload':
        require(drift is None and not case['released'] and not case['reserve_pass'], 'fabricated approach')
        return dict(name=case['name'], group=case['group'], drift_mm=None, peak_mm=None, peak_step=None,
                    exceeded_steps=None, advanced_after_excursion=False, released=False,
                    reserve_pass=False, reserve_and_entire_approach=False)
    values = np.asarray(drift)
    require(values.shape == (19,) and np.isfinite(values).all()
            and values[0] == 0 and values.min() >= 0, 'invalid drift')
    exceeded = (np.flatnonzero(values >= .05)+356).tolist()
    f = case['fourth']
    require(f['first_exceeded_step'] == (exceeded[0] if exceeded else None)
            and abs(values[15]-f['before_open_mm']) < 1e-10
            and abs(values[18]-f['after_open_mm']) < 1e-10
            and (case['phase'] == 'align_9') == (374 in exceeded), 'different decision evidence')
    return dict(name=case['name'], group=case['group'], drift_mm=values.tolist(),
                peak_mm=float(values.max()), peak_step=356+int(values.argmax()), exceeded_steps=exceeded,
                advanced_after_excursion=bool(exceeded and 374 not in exceeded),
                released=case['released'], reserve_pass=case['reserve_pass'],
                reserve_and_entire_approach=case['reserve_pass'] and not exceeded)


def summarize(report, rows):
    require(len(rows) == len(report['cases']), 'missing approach')
    counts = {}
    for case, row in zip(report['cases'], rows):
        require(row == classify(case, row['drift_mm']), 'inconsistent approach')
        group = counts.setdefault(row['group'], dict(scheduled=0, observed=0, exceeded=0, advanced_after_excursion=0,
                                  reserve_pass=0, reserve_and_entire_approach=0))
        group['scheduled'] += 1
        group['observed'] += int(row['drift_mm'] is not None)
        group['exceeded'] += int(bool(row['exceeded_steps']))
        for key in ('advanced_after_excursion', 'reserve_pass', 'reserve_and_entire_approach'):
            group[key] += int(row[key])
    return counts


def check(root, path, development=None):
    report = read(path)
    batch = run.manifest(development)
    verifier = stress if development is not None else audit
    require(report['evidence_verified'] and report['stage'] == batch['stage']
            and report['verifier_sha256'] == sha(Path(verifier.__file__))
            and sha(root/'registration.json') == report['batch_sha256'] == run.parent.digest(batch),
            'different batch')
    require(all(report[k] == v for k, v in verifier.summarize(report['cases'], batch).items()), 'different scores')
    rows = [classify(c, trace(root/c['name'], c)) for c in report['cases']]
    return dict(report_sha256=sha(path), counts=summarize(report, rows), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('factorial', type=Path)
    parser.add_argument('stress', type=Path)
    parser.add_argument('--reports', type=Path, default=run.RESULT.parent)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main = args.reports/'summary.json'
    data = dict(id='bilateral_reserve_path_v1', post_hoc=True, verifier_sha256=sha(Path(__file__)),
                steps=list(range(356, 375)), limit_mm=.05, factorial=check(args.factorial, main),
                stress=check(args.stress, args.reports/'stress.json', main))
    run.base.write(args.out, data)
    for stage in ('factorial', 'stress'):
        print(stage, [r['name'] for r in data[stage]['cases'] if r['advanced_after_excursion']])
