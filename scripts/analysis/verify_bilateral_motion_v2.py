"""Motion v2 independent opening geometry, command matching and full endpoint replay."""
import argparse
from pathlib import Path

import numpy as np

import verify_bilateral_motion_v1 as v1
from verify_bilateral_motion_v1 import read, require, sha
import run_bilateral_motion_v2 as run


def fourth_target(positions, v, item):
    first, earlier, before, after, final = positions
    initial = before-earlier
    recent = after-before
    delta = after-first
    predicted = delta+5*recent
    forecast = float(np.linalg.norm(predicted)*1000)
    expected = (forecast < .050 and recent@initial > 0 and recent@recent > initial@initial
                and delta@delta > (before-first)@(before-first) and delta@recent > 0)
    require(item.get('outward', False) == bool(expected), 'wrong outward refresh decision')
    if not expected:
        return v1.previous.check_fourth(positions[[0, 2, 3, 4]], v, 2., item)
    require(item['refreshed'] and 'lead' not in item and 'returning' not in item
            and abs(forecast-item['forecast_mm']) < 1e-8 and np.linalg.norm(delta) < .00005, 'refresh state')
    measured = first+delta/np.linalg.norm(delta)*min(.0000125, np.linalg.norm(delta))
    start = first-.002*v
    direction = measured-start
    target = measured if np.linalg.norm(direction) <= .002 else start+.002*direction/np.linalg.norm(direction)
    tip = np.asarray(item['tip_m'])
    require(np.linalg.norm(target-item['target_m']) < 1e-11 and np.linalg.norm(target-start) <= .002+1e-12
            and direction@v > 0 and np.linalg.norm(target-first) <= .0000125+1e-12
            and np.linalg.norm(target-after) < .00005 and np.linalg.norm(tip-target) < .00005, 'stroke or tip')
    for point, key in zip((first, target, tip), ('original_drift_mm', 'residual_mm', 'tip_error_mm')):
        value = float(np.linalg.norm(final-point)*1000)
        require(abs(value-item[key]) < 1e-8 and (key == 'original_drift_mm' or value < .05), 'closure mismatch')
    return target


def check_aim(d, nodes, v):
    frames = [f['phase'] for f in d['tracking']]
    active = [i for i, rec in enumerate(d['monitor']) if rec['stage'] == 'active']
    records = d['multipoint']['aims']
    require(len(records) == len(d['tissue']['cut_events']) == 4 and len(active) == 442, 'wrong cut count')
    fk = run.base.CutterFK(**{k: np.asarray(x) if isinstance(x, list) else x
                             for k, x in read(run.base.FK)['calibration'].items()})
    for j, row in enumerate((3, 5, 7, 9)):
        first, opening, closure = (active[frames.index(f'{phase}_{row}')]-1 for phase in ('align', 'advance', 'cut'))
        item = records[j]
        require(opening-first == (33 if j == 0 else 18) and closure-opening == 15
                and (item['row'], item['opening_frame'], item['closure_frame']) == (row, opening, closure),
                'incorrect opening time')
        xyz = nodes[[first, opening-6, opening-3, opening, closure]]
        points = (xyz[:, row-1, 11]+xyz[:, row, 12])/2-.0001*v
        limit = d['protocol']['max_advance_mm'][j]
        if row == 9:
            require(limit == 2., 'different fourth stroke')
            target = fourth_target(points, v, item)
        else:
            require(not {'returning', 'outward', 'lead'}.intersection(item), 'premature correction')
            target = v1.mp.check_endpoint(points[[0, 2, 3, 4]], v, limit, item)
        start, end = d['moves'][1+4*j:3+4*j]
        actual = fk.pose(end['q'])[:, 3]
        require(start['closed'] and not end['closed']
                and np.linalg.norm(fk.pose(start['q'])[:, 3]-(points[0]-.001*limit*v)) <= 1e-6
                and np.linalg.norm(actual-target) <= 1e-6 and np.linalg.norm(actual-item['tip_m']) <= 1e-5,
                'incorrect cutter kinematics')
    return records


def score(folder, batch, pin):
    result = v1.score(folder, batch, pin, check_aim=check_aim)
    data = read(folder/'result.json')
    result['command_sha256'] = run.parent.digest(dict(
        moves=data['moves'], decisions=data['decisions'], events=data['events'],
        cut_events=data['tissue']['cut_events'], approach_guard=data.get('approach_guard')))
    return result


def match(folder, old_folder, row, before):
    d = read(folder/'result.json')
    ref = v1.reserve.verified_archive(old_folder, before)
    require(sha(old_folder/'centre.npz') == before['centre_sha256'] and row['prefix'] == before['prefix'],
            'different preparation evidence')
    i = next(j for j, frame in enumerate(d['monitor']) if frame['stage'] == 'active' and frame['step_before'] == 373)
    require(d['monitor'][:i+1] == ref['monitor'][:i+1] and d['tracking'][:374] == ref['tracking'][:374]
            and d['moves'][:14] == ref['moves'][:14] and d['decisions'][:15] == ref['decisions'][:15]
            and d['events'] == ref['events'] and d['setup'] == ref['setup']
            and d['approach_guard'] == ref['approach_guard'], 'different history at opening')
    with np.load(folder/'support.npz', allow_pickle=False) as x, np.load(
            old_folder/'support.npz', allow_pickle=False) as y:
        require(all(np.array_equal(x[k][:i+1], y[k][:i+1]) for k in ('nodes', 'tcp')), 'unmatched observation')
    with np.load(folder/'centre.npz', allow_pickle=False) as x, np.load(
            old_folder/'centre.npz', allow_pickle=False) as y:
        require(np.array_equal(x['centre'][:374], y['centre'][:374])
                and np.array_equal(x['rest'], y['rest']), 'different strain data')
    row.update(previous_both=before['both_pass'], previous_released=before['released'],
               replicated=all(row[k] == before[k] for k in ('support_sha256', 'centre_sha256')),
               paired_steps=374, outward=bool(row['aim'][-1].get('outward')))
    row['unchanged_commands'] = d['moves'] == ref['moves'] and d['decisions'] == ref['decisions']
    if not row['outward']:
        require(row['replicated'] and row['unchanged_commands'] and d['tissue'] == ref['tissue'],
                'changed motion without intervention')
    else:
        require(not row['unchanged_commands'] and d['moves'][14] != ref['moves'][14],
                'no change to the fourth advance')


def summarize(rows, batch, reference):
    require(len(rows) == len(batch['cases']) and {r['name'] for r in rows} == set(batch['cases']), 'grid')
    counts = {}
    for r in rows:
        n = r['name']
        old = reference[n]
        require(r['paired_steps'] == 374 and r['prefix'] == old['prefix'] and r['setup'] == old['setup']
                and r['previous_released'] == old['released'] and r['fourth']['trajectory_mm'] == old['fourth']['trajectory_mm']
                and r['outward'] == bool(r['aim'][-1].get('outward'))
                and r['replicated'] == all(r[k] == old[k] for k in ('support_sha256', 'centre_sha256'))
                and r['unchanged_commands'] != r['outward']
                and (r['outward'] or r['replicated']), 'unverified trajectory comparison')
        counts[n] = v1.valid_row(r)
    pairs = {}
    for key in batch['motion']['groups']:
        names = [key+'_'+s for s in ('plus', 'minus')]
        require(reference[names[0]]['prefix'] == reference[names[1]]['prefix'], 'unmatched preparation')
        pairs[key] = sum(counts[n] for n in names)
    return dict(scheduled=len(rows), qualified=sum(counts.values()), by_pair=pairs,
                controls=sum(counts[k] for k in batch['motion']['controls']),
                refreshed=[r['name'] for r in rows if r['outward']],
                unchanged=sum(r['unchanged_commands'] for r in rows),
                matched_support_and_centre=sum(r['replicated'] for r in rows),
                lost=[r['name'] for r in rows if r['previous_released'] and not r['released']],
                target_met=all(counts.values()))


def verify(root, archive):
    batch = run.manifest()
    _, pin = v1.initial.sources(root, batch)
    ref = read(run.motion.RESULT)
    require(sha(Path(v1.__file__)) == ref['verifier_sha256'] and sha(archive/'registration.json') == ref['batch_sha256'],
            'motion v1 mismatch')
    require(all(ref[k] == val for k, val in v1.summarize(ref['cases'], run.motion.manifest()).items()),
            'different v1 scores')
    reference = {r['name']: r for r in ref['cases']}
    rows = []
    for n in batch['cases']:
        row = score(root/n, batch, pin)
        match(root/n, archive/n, row, reference[n])
        rows.append(row)
    return dict(id=batch['refresh']['id'], verifier_sha256=sha(Path(__file__)), evidence_verified=True,
                batch_sha256=pin, **summarize(rows, batch, reference), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    for key in ('archive', 'out', 'csv'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.archive)
    v1.write_report(args, report)
    print({k: report[k] for k in ('controls', 'qualified', 'refreshed', 'unchanged', 'lost', 'target_met')})
