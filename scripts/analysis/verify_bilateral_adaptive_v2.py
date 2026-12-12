"""Replay full adaptive trials and verify an early stop for a moving cut target."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import verify_bilateral_adaptive_v1 as original
from verify_bilateral_adaptive_v1 import ARMS, coordinated, grid, prior, read, require, runner, sha

TOLERANCE_MM = .050  # Unchanged closure guard in run_bilateral_cut_v1.Trial.cut.


def target_drift(nodes, row, start, end):
    """Displacement of the material diagonal. The constant aim offset cancels."""
    require(0 <= start < end < len(nodes) and row in prior.tension.TARGETS, 'invalid planning interval')
    pair = nodes[[start, end]]
    shift = ((pair[1, row-1, 11]-pair[0, row-1, 11]) +
             (pair[1, row, 12]-pair[0, row, 12]))*500
    require(np.isfinite(shift).all(), 'invalid diagonal')
    return float(np.linalg.norm(shift))


def closure_checks(records, frames, nodes, failed):
    """Map active step numbers back to physics ticks, including completed pauses."""
    indices = [k for k, f in enumerate(records) if f['stage'] == 'active']
    require(len(indices) == len(frames), 'missing active samples')
    phases = [f['phase'] for f in frames]
    checks = []
    for i, row in enumerate(prior.tension.TARGETS):
        start, stop = ('align_'+str(row), 'advance_'+str(row))
        require(start in phases and stop in phases, 'missing target phase')
        a, b = phases.index(start), phases.index(stop)
        end = b+15
        require(a > 0 and b-a == (33 if i == 0 else 18) and phases[a:end] == [start]*(b-a)+[stop]*15
                and (len(frames) == end if failed and i == 3 else
                     len(frames) > end and phases[end] == 'cut_'+str(row)),
                'incorrect approach sequence')
        # Regrasp occurs between reviews and planning. Always use the last
        # physical sample before alignment, including the last settle frame.
        first, last = indices[a]-1, indices[end-1]
        require(last-first == end-a, 'unexpected intervention during approach')
        drift = target_drift(nodes, row, first, last)
        stale = drift >= TOLERANCE_MM
        require(stale == (failed and i == 3), 'closure guard disagrees with the material trajectory')
        checks.append(dict(row=row, planned_frame=first, approach_end_frame=last, drift_mm=drift, stale=stale))
    return checks


def prefix_feedback(d, centre, rest, u):
    """Independently verify all commands and strains up to the fourth closure guard."""
    frames = d['tracking']
    closures = [0]*176+[1]*71+[2]*71+[3]*71
    require([f['closures'] for f in frames] == closures and centre.shape == (389, 14, 2, 3)
            and rest.shape == (14,) and np.all(rest > 0), 'wrong pre-closure schedule')
    cfg = d['control']
    extensions = np.linalg.norm(centre[:, :, 1]-centre[:, :, 0], axis=2)/rest-1
    schedule = {start+t: (t, i) for i, start in enumerate((184, 255, 326), 1) for t in cfg['review_ticks']}
    require(len(d['decisions']) == len(schedule) == 15, 'wrong number of feedback decisions')
    decisions = iter(d['decisions'])
    pull, origins = .2, d['origins'].copy()
    event = d['events'][0]
    for i, f in enumerate(frames, 1):
        closure = f['closures']
        begin = (0, 3, 5, 7)[closure]+2
        strain = float(np.median(extensions[i-1, begin:13]))
        require((.02 if closure else .04) <= strain <= .25 and abs(strain-f['strain']) < 1e-10
                and abs(extensions[i-1, cfg['sentinel_row']]-f['fixed_strain']) < 1e-10
                and f['pull_mm'] == pull, 'strain or traction mismatch')
        if i == event['start']+1:
            origins[event['arm']] = event['origin']
        if i not in schedule:
            continue
        decision = next(decisions)
        require((decision['step'], decision['tick'], decision['closures']) == (i, *schedule[i])
                and f['phase'] == 'review_'+str(prior.tension.TARGETS[closure-1])
                and f['tick'] == decision['tick'], 'wrong feedback phase')
        expected = prior.tension.decision(cfg, 'feedback', pull, f['strain'])
        require(all(decision[k] == value for k, value in expected.items()), 'incorrect feedback')
        prior.tension.check_motion(decision, origins, u)
        pull = decision['after_mm']


def prefix_support(d, nodes, tcp, u, v, centre):
    """Check every recorded sample without inventing a final release or missing frames."""
    records, event = d['monitor'], d['events'][0]
    n = len(records)
    require(nodes.shape == (n, 14, 24, 3) and tcp.shape == (n, 2, 3, 4), 'incomplete support history')
    closed = d['checkpoints']['closed']
    refs = {a: prior.monitor.reference(closed['contacts'][a]) for a in ARMS}
    common = {a: set(r) for a, r in refs.items()}
    count = 0
    for k, record in enumerate(records):
        paused = event['start'] <= k <= event['end']
        require(abs(record['time_s']-closed['t']-(k+1)*.05) < 1e-8 and record['step_before'] == count,
                'unobserved frame')
        if not paused:
            f = d['tracking'][count]
            require(record['stage'] == 'active' and f['time_s'] == record['time_s']
                    and f['closures'] == record['closures'] and np.array_equal(nodes[k, :, 11:13], centre[count]),
                    'active frame mismatch')
        for j, (arm, sign) in enumerate(ARMS.items()):
            contacts = record['contacts'][arm]
            h = prior.monitor.measure(nodes[k], tcp[k, j], contacts, refs[arm], common[arm], sign*u, v,
                                      0 if sign == 1 else -1, d['grip']['layer_m'], 3, 2.5, d['recovery']['slip_mm'])
            require(h == record['health'][arm], 'invalid health')
            if paused and arm == event['arm'] and k <= event['reclosed']:
                if k == event['start']:
                    require(sorted(common[arm]) == event['previous_ids'], 'previous support')
                if k == event['reclosed']:
                    refs[arm] = prior.monitor.reference(contacts)
                    common[arm] = set(refs[arm])
                    require(sorted(common[arm]) == event['new_ids'], 'new support')
                continue
            require(h['state'] == 'stable', 'unaddressed loss')
            common[arm].intersection_update(h['retained'])
            if not paused:
                require(f[arm]['ids'] == [c['node'] for c in contacts]
                        and abs(f[arm]['deepest_mm']-h['deepest_mm']) < 1e-9, 'invalid tracking')
                if count == 127:
                    require(sorted(common[arm]) == d['preload_ids'][arm], 'preload continuity')
        count += int(not paused)
    require(count == len(d['tracking']) == 389, 'missing active prefix')
    return dict(observed_steps=n, active_steps=count, final_epoch_nodes={a: len(ids) for a, ids in common.items()})


def stopped(folder, batch, old, d, nodes, tcp, u, v):
    """A fourth-stroke stop remains a failure, even when both arms recovered."""
    require(d['phase'] == 'advance_9' and d['error'] == 'stale target at closure' and not d['passed']
            and 'continuous_ids' not in d and 'ready' not in d['checkpoints'], 'unknown rejection')
    registered = read(folder/'protocol.json')
    require(d['adaptation'] == registered['adaptation'] == batch['adaptation']
            and registered['setup'] == dict(steps=[], probes=[], actions=[]), 'registration drift')
    setup = original.verify_setup(folder, d, nodes, tcp, u, v)
    effective = dict(d, grip=d['effective_grip'])
    loaded, support = grid.initial_support(folder, effective)
    require(loaded and setup['accepted'] and prior.guards(d['rcm']), 'invalid initial grip or motion')
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    challenge = grid.check_challenge(effective, nodes, tcp, v)
    restored = grid.recovery(folder, effective, challenge, nodes, tcp, rest, u, v)
    require(challenge and restored, 'missing recovery')
    prefix_feedback(effective, centre, rest, u)
    history = prefix_support(effective, nodes, tcp, u, v, centre)
    baseline = prior.parent.DamageBaseline(read(folder/'uncut.json'))
    for n in (3, 5, 7):
        prior.parent.check_table(baseline, read(folder/f'edges_{n}.json'), n)
    stats = d['tissue']
    events = stats['cut_events']
    require(read(folder/'edges_7.json') == read(folder/'final.json') and not (folder/'edges_9.json').exists()
            and len(events) == 3 and not stats['torn'] and stats['cut']+stats['seam_releases'] == 14
            and sum(e['constraints'] for e in events) == stats['cut']
            and all(e['arm'] == 'psm2' and e['constraints'] > 0 and abs(e['from_angle']-.5) < 1e-6
                    and abs(e['to_angle']) < 1e-6 for e in events), 'unexplained damage at stop')
    require(len(d['moves']) == 15 and all(m['accepted'] for m in d['moves']) and not d['moves'][-1]['closed']
            and len(d['room_mm']) == 3 and min(d['room_mm']) > 0, 'unexpected cutter motion')
    return dict(name=folder.name, fault=d['slot']['fault'], setup=setup, previous_completed=old['completed'],
                completed=False, initial_grip=True, initial=support, challenge=challenge, recovery=restored,
                replicated=d['support_sha256'] == old.get('support_sha256'), monitored_steps=len(nodes),
                result_sha256=sha(folder/'result.json'), support_sha256=d['support_sha256'],
                closures=3, torn=0, rows=7, history=history, rejection=d['error'])


def score(folder, batch, old):
    d = read(folder/'result.json')
    if d['passed'] or d.get('error') == 'repeat probe transfer failed':
        result = original.score(folder, batch, old)
    else:
        d = grid.verify_registration(folder, folder.name, batch['previous']['screen'],
                                     sha(folder.parent/'registration.json'))
        with np.load(folder/'support.npz', allow_pickle=False) as z:
            result = stopped(folder, batch, old, d, z['nodes'], z['tcp'], z['u'], z['v'])
    if result['initial_grip']:
        with np.load(folder/'support.npz', allow_pickle=False) as z:
            result['aim'] = closure_checks(d['monitor'], d['tracking'], z['nodes'], not d['passed'])
    return result


def verify(root, first):
    batch = read(root/'registration.json')
    require(batch == coordinated.manifest(), 'coordinated registration changed')
    earlier = original.verify(first)
    previous = read(runner.PARENT)
    old = {r['name']:r for r in previous['cases']}
    outcomes = read(root/'outcomes.json')
    names = batch['previous']['screen']['cases']
    require(set(names) == set(outcomes) == {f.name for f in root.iterdir() if f.is_dir()}
            and all(read(root/n/'result.json')['outcome'] == outcomes[n] for n in names), 'incomplete collection')
    results = [score(root/n, batch, old[n]) for n in names]
    comparison = original.compare(results)
    before = {r['name']:r['support_sha256'] for r in earlier['cases'] if r['completed']}
    identical = sum(r['name'] in before and before[r['name']] == r['support_sha256'] for r in results)
    comparison.update(first_batch_sha256=earlier['batch_sha256'], first_counts=earlier['counts'],
                      first_completed=len(before), identical_to_first=identical)
    comparison['target_met'] &= identical == len(before)
    return dict(id=batch['adaptation']['coordination']['id'], evidence_verified=True, comparison=comparison,
                counts=grid.counts(results), batch_sha256=sha(root/'registration.json'),
                verifier_sha256=sha(Path(__file__)), parent_verifier_sha256=sha(Path(original.__file__)),
                cases=results)


def flat_row(row):
    entry = original.flat_row(row)
    entry['initial_grip'] = row['initial_grip']
    for check in row.get('aim', []):
        entry[f"row_{check['row']}_drift_mm"] = check['drift_mm']
    return entry


def save(summary, out, csv_path):
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write('\n')
    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [flat_row(r) for r in summary['cases']]
        with csv_path.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(summary['comparison'])
    print(summary['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--first', type=Path, required=True, help='first raw screen')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    save(verify(args.root, args.first), args.out, args.csv)
