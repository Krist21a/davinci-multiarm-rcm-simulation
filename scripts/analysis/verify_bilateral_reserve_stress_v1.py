"""Score the registered stress grid, retaining transport refusals before slip injection."""
import argparse
import csv
from pathlib import Path

import numpy as np

import verify_bilateral_reserve_v1 as audit
from verify_bilateral_reserve_v1 import ARMS, initial, parent, prior, read, require, run, sha


def check_transport(folder, row):
    """Reconstruct all 128 executed preload steps. Never synthesize the unexecuted interval."""
    d = read(folder/'result.json')
    nodes, tcp, u, v = initial.entry(folder, d)
    require(len(d['tracking']) == len(nodes) == 128 and d['error'].endswith(' excessive slip')
            and 'origins' not in d and not d['room_mm'] and not d['passed']
            and set(d['checkpoints']) == {'outside', 'open', 'entry', 'candidate_0', 'closed', 'loaded'},
            'unexpected preload sequence')
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
        require(np.array_equal(centre, nodes[:, :, 11:13]) and rest.shape == (14,) and np.all(rest > 0),
                'invalid preload geometry')
        strain = np.linalg.norm(centre[:, :, 1]-centre[:, :, 0], axis=2)/rest-1
    closed = d['checkpoints']['closed']
    for k, (frame, sample) in enumerate(zip(d['monitor'], d['tracking'])):
        require(frame['stage'] == 'active' and frame['time_s'] == sample['time_s']
                and abs(frame['time_s']-closed['t']-(k+1)*.05) < 1e-8
                and sample['phase'] == 'preload' and sample['tick'] == k+1
                and frame['closures'] == sample['closures'] == 0 and sample['pull_mm'] == .2
                and abs(sample['strain']-np.median(strain[k, 2:13])) < 1e-10
                and abs(sample['fixed_strain']-strain[k, d['control']['sentinel_row']]) < 1e-10,
                'missing step or invalid preload strain')
    for j, (arm, sign) in enumerate(ARMS.items()):
        ref = prior.monitor.reference(closed['contacts'][arm])
        retained = set(ref)
        for k, f in enumerate(d['monitor']):
            support = prior.monitor.measure(nodes[k], tcp[k, j], f['contacts'][arm], ref, retained,
                                            sign*u, v, 0 if sign == 1 else -1, d['grip']['layer_m'], 3, 2.5, .15)
            require(support == f['health'][arm] and support['state'] == 'stable'
                    and d['tracking'][k][arm]['ids'] == [c['node'] for c in f['contacts'][arm]],
                    'unverified support during preload')
            retained.intersection_update(support['retained'])
        require(sorted(retained) == d['preload_ids'][arm], 'unmatched persistent points')
    row['preload_only'] = initial.initial_window(folder, d, nodes, tcp, u, v, 128)


def check_refusal(row, batch):
    slot = batch['placements'][row['name']]
    inputs = batch['cases'][row['name']]
    arm = row['rejection'].split()[0]
    second = row['entry_second_mm']
    points = row['setup']['deep_observations'][0]['ids']['psm1']
    require(arm in ARMS and row['rejection'] == arm+' excessive slip'
            and row['initial'][arm]['transport_mm'] < .16 and row['failed_gate'] == 'transport'
            and row['setup']['accepted'] and row['prefix']['steps'] == 128
            and row['preload_only']['frames'] == 129
            and all(row['preload_only'][a]['min_deep'] >= 2 for a in ARMS), 'unverified preload stop')
    require(all(row[k] == slot[k] for k in ('source', 'variant', 'group'))
            and row['placement_mm'] == slot['offset_mm'] and row['offset_v_mm'] == inputs['offset_v_mm']
            and row['layer_mm'] == inputs['layer_m']*1000 and row['friction'] == inputs['friction']
            and row['depth_mm'] == inputs['depth_mm'] and row['outcome'] == 'rejected'
            and (second is None) == (len(points) < 2)
            and row['marginal'] == (second is not None and 0 < second < .1*row['layer_mm'])
            and row['reserve_correction'] == (row['marginal'] and slot['flags'][0])
            and row['rate_active'] == (row['marginal'] and slot['flags'][1]), 'incorrect preload slot')
    require(all(not row[k] for k in ('initial_grip', 'pre_pass', 'signal_hit', 'closures', 'completed',
            'continuous_pass', 'released', 'both_pass', 'reserve_pass', 'replicated'))
            and row['primary'] is row['physical_recovery'] is None
            and not any(k in row for k in ('fourth', 'pre', 'hold', 'feedback', 'aim')), 'unexecuted actions')


def summarize(rows, batch):
    require(batch['stage'] == 'stress' and len(rows) == len(batch['cases']) == 12
            and {r['name'] for r in rows} == set(batch['cases']), 'incomplete stress grid')
    executed = [r for r in rows if r['phase'] != 'preload']
    audit.check_slots(executed, dict(batch, cases={r['name']: batch['cases'][r['name']] for r in executed}))
    for r in rows:
        if r['phase'] == 'preload':
            check_refusal(r, batch)
    controls = [r for r in rows if r['group'] == 'control']
    require(len(controls) == 4 and all(r['replicated'] and r['completed'] and r['released'] for r in controls),
            'unmatched control')
    results = {}
    for group in ('near', 'fresh'):
        cases = [r for r in rows if r['group'] == group]
        require(len(cases) == 4 and len({r['source'] for r in cases}) == 4, 'wrong denominator')
        for a in cases:
            if a['offset_v_mm'] < 0:
                continue
            other = a['source'].removesuffix('_plus')+'_minus'
            b = next(r for r in cases if r['source'] == other)
            require(a['prefix'] == b['prefix'] and a['setup'] == b['setup']
                    and a['offset_v_mm'] == -b['offset_v_mm'] > 0, 'unmatched signed pair')
        observed = [r for r in cases if r['phase'] != 'preload']
        for r in observed:
            require(r['reserve_pass'] == (r['both_pass'] and r['pre']['psm1']['second_margin_mm'] >= .05),
                    'incorrect reserve claim')
        result = parent.tally(cases)
        result.update(reserve_corrections=sum(r['reserve_correction'] for r in cases),
                      rate_changes=sum(bool(r['feedback']['slowed']) for r in observed),
                      reserve_pass=sum(r['reserve_pass'] for r in cases), preload_stops=4-len(observed),
                      fourth_observed=len(observed),
                      minimum_margin_mm=min((r['pre']['psm1']['second_margin_mm'] for r in observed), default=None),
                      worst_open_mm=max((r['fourth']['after_open_mm'] for r in observed), default=None))
        results[group] = result
    return dict(reproduced=4, selected=rows[0]['variant'], groups=results,
                targets={k: value['reserve_pass'] == 4 for k, value in results.items()})


def verify(root, archive, evidence):
    batch = run.manifest(evidence)
    _, pin = initial.sources(root, batch)
    ref, development = read(run.REFERENCE), read(evidence)
    require(ref['verifier_sha256'] == sha(Path(audit.previous.__file__))
            and development['verifier_sha256'] == sha(Path(audit.__file__))
            and development['parent_sha256'] == sha(run.REFERENCE), 'earlier verifier drift')
    recomputed = audit.summarize(development['cases'], run.manifest())
    require(all(development[k] == value for k, value in recomputed.items()), 'development tally mismatch')
    reference = {r['name']: r for r in ref['cases']}
    rows = []
    for name in batch['cases']:
        row = audit.score(root/name, batch, pin, reference, archive)
        if row['phase'] == 'preload':
            check_transport(root/name, row)
        rows.append(row)
    return dict(id=batch['reserve_study']['id'], stage='stress', parent_sha256=sha(run.REFERENCE),
                batch_sha256=pin, development_sha256=sha(evidence), development_selected=development['selected'],
                diagnostic_only=development['selected'] is None,
                verifier_sha256=sha(Path(__file__)), scorer_sha256=sha(Path(audit.__file__)),
                evidence_verified=True, **summarize(rows, batch), cases=rows)


def flat_row(r):
    if r['phase'] == 'preload':
        row = audit.previous.flat_row(r)
        row.update(source=r['source'], variant=r['variant'], entry_second_mm=r['entry_second_mm'],
                   marginal=r['marginal'], reserve_correction=r['reserve_correction'],
                   slowed_steps=None, reserve_pass=False, review_7_pull_mm=None, review_7_strain=None,
                   before_open_mm=None, after_open_mm=None, normal_drift_mm=None, first_exceeded_step=None)
    else:
        row = audit.flat_row(r)
    row['observed_initial_frames'] = (r.get('pre') or r['preload_only'])['frames']
    row['failed_gate'] = r.get('failed_gate')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    for key in ('archive', 'development', 'out', 'csv'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.archive, args.development)
    entries = [flat_row(r) for r in report['cases']]
    require(all(set(entry) == set(entries[0]) for entry in entries), 'incomplete columns')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    run.base.write(args.out, report)
    with args.csv.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)
    print({k: report[k] for k in ('stage', 'diagnostic_only', 'selected', 'reproduced', 'targets', 'batch_sha256')})
