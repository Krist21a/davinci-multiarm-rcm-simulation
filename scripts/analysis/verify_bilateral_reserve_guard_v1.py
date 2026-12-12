"""Verify the fourth-approach guard against the four previously scored neighbour trials."""
import argparse
from pathlib import Path

import numpy as np

import verify_bilateral_reserve_path_v1 as motion
import verify_bilateral_reserve_stress_v1 as stress
from verify_bilateral_reserve_v1 import initial, old, read, require, run, sha
import run_bilateral_reserve_guard_v1 as guard


def classify(values):
    """An independent screen in step order, including equality at the limit."""
    require(len(values) == 19 and values[0] == 0 and np.isfinite(values).all()
            and min(values) >= 0, 'incomplete observations')
    first = next((step for step, mm in enumerate(values, 356) if mm >= .050), None)
    return dict(first_step=first, peak_mm=max(values), final_mm=values[-1], veto=first is not None)


def trajectory(folder, d, previous, before, source, trace):
    active = [k for k, frame in enumerate(before['monitor']) if frame['stage'] == 'active']
    end = active[373]+1
    expected = classify(trace['drift_mm'])
    veto = expected['veto']
    n, m = (end, 374) if veto else (len(before['monitor']), len(before['tracking']))
    require(len(d['monitor']) == n and d['monitor'] == before['monitor'][:n]
            and len(d['tracking']) == m and d['tracking'] == before['tracking'][:m],
            'different grasp or timeline')
    with np.load(folder/'support.npz', allow_pickle=False) as z, np.load(
            previous/'support.npz', allow_pickle=False) as p:
        require(all(np.array_equal(z[k], p[k][:n]) for k in ('nodes', 'tcp'))
                and all(np.array_equal(z[k], p[k]) for k in ('u', 'v'))
                and old.prefix(folder, d, z['nodes'], z['tcp']) == source['prefix'], 'unmatched preparation or path')
        indices = active[355:374]
        nodes = z['nodes'][indices]
        points = (nodes[:, 8, 11]+nodes[:, 9, 12])/2-.0001*z['v']
        values = (np.linalg.norm(points-points[0], axis=1)*1000).tolist()
    with np.load(folder/'centre.npz', allow_pickle=False) as z, np.load(
            previous/'centre.npz', allow_pickle=False) as p:
        require(np.array_equal(z['centre'], p['centre'][:m]) and np.array_equal(z['rest'], p['rest']),
                'different feedback geometry')
    require(values == trace['drift_mm'] and classify(values) == d['approach_guard'] == expected,
            'incorrect excursion or guard')
    return expected


def score(folder, previous, batch, pin, source, trace):
    d = initial.registration(folder, batch, pin)
    before = read(previous/'result.json')
    require(folder.name == previous.name == source['name'] == trace['name']
            and sha(previous/'result.json') == source['result_sha256']
            and sha(previous/'protocol.json') == source['protocol_sha256']
            and sha(previous/'support.npz') == source['support_sha256']
            and sha(previous/'centre.npz') == source['centre_sha256'], 'different reference evidence')
    result = trajectory(folder, d, previous, before, source, trace)
    stopped = result['veto']
    require(all(d[k] == before[k] for k in ('setup', 'grip', 'effective_grip', 'reserve', 'preload_ids',
            'transport_mm', 'events', 'origins', 'slot', 'placement', 'recovery'))
            and d['decisions'] == before['decisions'][:15 if stopped else 20]
            and d['moves'] == before['moves'][:14 if stopped else 18]
            and d['room_mm'] == before['room_mm'][:3 if stopped else 4]
            and d['multipoint']['aims'] == before['multipoint']['aims'][:3 if stopped else 4],
            'different setup, recovery, feedback or cutter sequence')
    checkpoints = before['checkpoints']
    if stopped:
        checkpoints = {k: v for k, v in checkpoints.items()
                       if k not in ('cut_9', 'ready') and not k.startswith('release_')}
    require(d['checkpoints'] == checkpoints, 'changed snapshots')
    last = 7 if stopped else 9
    for k in ['uncut']+['edges_'+str(j) for j in range(3, last+1, 2)]:
        require(read(folder/(k+'.json')) == read(previous/(k+'.json')), 'changed constraint table')
    stats = d['tissue']
    require(not stats['torn'] and stats['cut']+stats['seam_releases'] == 2*last
            and stats['cut_events'] == before['tissue']['cut_events'][:3 if stopped else 4],
            'unexpected damage or closure')
    if stopped:
        require(not d['passed'] and d['phase'] == 'align_9' and d['error'] == 'fourth alignment exceeded drift limit'
                and not (folder/'edges_9.json').exists() and 'continuous_ids' not in d
                and len(d['moves']) == 14 and d['moves'][-1]['closed']
                and read(folder/'final.json') == read(folder/'edges_7.json'), 'advance after a crossing')
    else:
        require(source['released'] and d['passed'] and d['phase'] == 'complete'
                and d['continuous_ids'] == before['continuous_ids']
                and d['support_sha256'] == source['support_sha256']
                and d['centre_sha256'] == source['centre_sha256']
                and read(folder/'final.json') == read(previous/'final.json'), 'changed clear trajectory')
    return dict(name=folder.name, **result, matched_steps=len(d['tracking']), phase=d['phase'],
                closures=len(stats['cut_events']), last_row=last, previous_released=source['released'],
                released=d['passed'], result_sha256=sha(folder/'result.json'), support_sha256=d['support_sha256'],
                centre_sha256=d['centre_sha256'], protocol_sha256=sha(folder/'protocol.json'))


def summarize(rows, sources, paths):
    require(len(rows) == 4 and {r['name'] for r in rows} == set(guard.NAMES), 'incomplete guard batch')
    changes = []
    for r in rows:
        name = r['name']
        expected = classify(paths[name]['drift_mm'])
        blocked = expected['veto']
        old_result = sources[name]
        require(all(r[k] == v for k, v in expected.items()) and r['previous_released'] == old_result['released']
                and r['released'] == (not blocked) and r['matched_steps'] == (374 if blocked else 442)
                and r['closures'] == (3 if blocked else 4) and r['last_row'] == (7 if blocked else 9)
                and r['phase'] == ('align_9' if blocked else 'complete')
                and (blocked or r['support_sha256'] == old_result['support_sha256']
                     and r['centre_sha256'] == old_result['centre_sha256']), 'inconsistent guard result')
        if r['released'] != r['previous_released']:
            changes.append(name)
    vetoes = sum(r['veto'] for r in rows)
    return dict(scheduled=4, vetoes=vetoes, unchanged_releases=4-vetoes, changed=changes,
                target_met=vetoes == 2 and changes == ['near_e_minus'])


def verify(root, archive):
    batch = guard.manifest()
    _, pin = initial.sources(root, batch)
    reference = read(guard.STRESS)
    paths = read(guard.PATHS)
    require(sha(archive/'registration.json') == reference['batch_sha256']
            and reference['verifier_sha256'] == sha(Path(stress.__file__))
            and paths['verifier_sha256'] == sha(Path(motion.__file__))
            and paths['stress']['report_sha256'] == sha(guard.STRESS), 'changed source study')
    sources = {r['name']: r for r in reference['cases']}
    traces = {r['name']: r for r in paths['stress']['cases']}
    rows = [score(root/n, archive/n, batch, pin, sources[n], traces[n]) for n in guard.NAMES]
    return dict(id=batch['guard']['id'], batch_sha256=pin, verifier_sha256=sha(Path(__file__)),
                stress_sha256=sha(guard.STRESS), paths_sha256=sha(guard.PATHS), evidence_verified=True,
                **summarize(rows, sources, traces), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.archive)
    run.base.write(args.out, report)
    print({k: report[k] for k in ('scheduled', 'vetoes', 'unchanged_releases', 'changed', 'target_met')})
