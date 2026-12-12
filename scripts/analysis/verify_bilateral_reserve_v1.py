"""Reconstruct the Phase 2.12 factorial experiment and its separately registered challenges."""
import argparse
import csv
from pathlib import Path

import numpy as np

import verify_bilateral_reseat_v1 as previous
from verify_bilateral_reseat_v1 import (ARMS, START, audit, grid, initial, mp, old, original,
                                        parent, prior, read, require, sha, stops)
import run_bilateral_reserve_v1 as run


def compressed_points(folder, d, u, v):
    """Use barycentric heights from the recorded meshes rather than controller-local gaps."""
    snapshot = folder/'psm1_entry.npz'
    with np.load(snapshot, allow_pickle=False) as z:
        nodes, pose = z['nodes'], z['tcp']
        ids = sorted(c['node'] for c in d['checkpoints']['entry']['contacts']['psm1'])
        points = nodes[ids]
        depths = prior.parent.audit.edge_depths(nodes[::24], points, u, v)
        local = (points-pose[:, 3])@pose[:, :3]
        hi, lo = [mp.projected_surface((z[k]-pose[:, 3])@pose[:, :3], z[k+'_faces'], local, sign)
                  for k, sign in zip(mp.run.grip.FACES, (1, -1))]
    half = d['grip']['layer_m']/2
    gaps = np.maximum(hi-local[:, 1], local[:, 1]-lo)
    require(len(set(ids)) == len(ids) and np.all((lo < local[:, 1]) & (local[:, 1] < hi) & (gaps < half)),
            'not compressed between opposing jaws')
    return [(i, float(1000*(half-gap))) for i, depth, gap in zip(ids, depths, gaps) if depth >= 2.5]


def entry_margin(folder, d, u, v):
    measured = compressed_points(folder, d, u, v)
    log = d['reserve']
    reported = log['points']
    require(len(reported) == len(measured) and all(item['node'] == i and abs(item['margin_mm']-x) < 1e-8
            for item, (i, x) in zip(reported, measured)), 'incorrect jaw reserve')
    second = sorted(x for _, x in measured)[-2] if len(measured) > 1 else None
    weak = second is not None and second < .1*(1000*d['grip']['layer_m'])
    reposition, slow = d['placement']['flags']
    require(log['marginal'] == weak and log['correction'] == (weak and reposition)
            and log['rate_active'] == (weak and slow), 'incorrect treatment trigger')
    return dict(entry_second_mm=second, marginal=weak, reserve_correction=weak and reposition,
                rate_active=weak and slow)


def verified_archive(old_dir, prev):
    raw = read(old_dir/'result.json')
    require(sha(old_dir/'result.json') == prev['result_sha256']
            and sha(old_dir/'support.npz') == prev['support_sha256'], 'different archive')
    with np.load(old_dir/'support.npz', allow_pickle=False) as z:
        require(old.prefix(old_dir, raw, z['nodes'], z['tcp']) == prev['prefix'], 'archive prefix')
    return raw


def archive_scope(archive, reference):
    """Descriptive check of the first-closure rule only. Does not contribute to ranking."""
    result = {}
    for name, prev in reference.items():
        folder = archive/name
        d = verified_archive(folder, prev)
        with np.load(folder/'psm1_entry.npz', allow_pickle=False) as z:
            points = compressed_points(folder, d, z['u'], z['v'])
        values = sorted(x for _, x in points)
        fraction = values[-2]/(1000*d['grip']['layer_m']) if len(values) >= 2 else None
        result[name] = dict(deep=len(values), second_fraction=fraction,
                            marginal=fraction is not None and fraction < .10)
    return result


def match_entry(folder, archive, source, prev):
    old_dir = archive/source
    verified_archive(old_dir, prev)
    for arm in ARMS:
        filename = arm+'_entry.npz'
        require(sha(folder/filename) == sha(old_dir/filename), 'unmatched first closure')


def setup_replay(folder, d, nodes, tcp, u, v, reserve):
    if not reserve['reserve_correction']:
        return previous.setup_replay(folder, d, nodes, tcp, u, v, None, None)
    log = d['setup']
    expected = [previous.observed(folder, d, stage, u, v) for stage in
                ['entry']+[p['name'] for p in log['probes']]]
    require(log['deep_observations'] == expected and 'reseat' in log
            and all(len(ids) >= 2 for row in expected for ids in row['ids'].values()), 'unsupported reseat')
    result = previous.check_reseat(folder, d, nodes, tcp, u, v)
    return dict(result, deep_observations=expected, reseated=True)


def rate(d, item, support, resumed, frame):
    cfg = d['control']
    for arm in ARMS:
        ids = item['deep'][arm]
        require([c['node'] for c in ids] == [i for i, _ in support[arm]]
                and all(abs(c['margin_mm']-x) < 1e-8 for c, (_, x) in zip(ids, support[arm])),
                'changed feedback support')
    pull, strain = frame['pull_mm'], frame['strain']
    negative = strain-cfg['target'] > cfg['deadband']
    limited = (d['reserve']['rate_active'] and frame['closures'] == 3 and frame['tick'] in (25, 28)
               and pull <= .05 and negative)
    ceiling = .0125 if limited else .025
    counts = sorted(len(support[a]) for a in ARMS)
    limit = .005 if resumed and negative and (counts[0] < 2 or counts == [2, 2]) else ceiling
    expected = prior.tension.decision(dict(cfg, max_step_mm=limit), 'feedback', pull, strain)
    require(item['reserve_limit_mm'] == ceiling and item['step_limit_mm'] == limit
            and all(item[k] == val for k, val in expected.items()), 'incorrect feedback limit or command')
    return expected['after_mm'], limit


def feedback(d, centre, rest, u, samples):
    cfg, frames = d['control'], d['tracking']
    total = {'complete': 442, 'align_9': 374, 'advance_9': 389}[d['phase']]
    schedule = [('preload', 128, 0)]
    for j, row in enumerate((3, 5, 7, 9)):
        schedule.extend([(f'align_{row}', 33 if j == 0 else 18, j), (f'advance_{row}', 15, j),
                         (f'cut_{row}', 8, j+1), (f'review_{row}', 30, j+1)])
    schedule.append(('return_ready', 15, 4))
    order = [(phase, k+1, c) for phase, length, c in schedule for k in range(length)]
    require([(f['phase'], f['tick'], f['closures']) for f in frames] == order[:total]
            and centre.shape == (total, 14, 2, 3) and rest.shape == (14,) and np.all(rest > 0), 'motion sequence')
    stretch = np.linalg.norm(centre[:, :, 1]-centre[:, :, 0], axis=2)/rest-1
    active = [k for k, row in enumerate(d['monitor']) if row['stage'] == 'active']
    event = d['events'][0] if d['events'] else None
    origins = d['origins'].copy()
    limit_log, relaxed = [], []
    pull, cursor = .2, 0
    for k, f in enumerate(frames):
        if event and k == START:
            origins[event['arm']] = event['origin']
        begin = (0, 3, 5, 7, 9)[f['closures']]+2
        strain = float(np.median(stretch[k, begin:13]))
        require(f['pull_mm'] == pull and (.02 if f['closures'] else .04) <= strain <= .25
                and abs(f['strain']-strain) < 1e-10
                and abs(f['fixed_strain']-stretch[k, cfg['sentinel_row']]) < 1e-10, 'strain or pull mismatch')
        if not f['phase'].startswith('review_') or f['tick'] not in cfg['review_ticks']:
            continue
        item = d['decisions'][cursor]
        require((item['step'], item['closures'], item['tick']) == (k+1, f['closures'], f['tick']),
                'wrong review time')
        pull, limit = rate(d, item, samples[active[k]], bool(event and active[k] > event['end']), f)
        prior.tension.check_motion(item, origins, u)
        if limit < .025:
            limit_log.append(k+1)
        if item['reserve_limit_mm'] == .0125:
            relaxed.append(k+1)
        cursor += 1
    require(cursor == len(d['decisions']) == (20 if total == 442 else 15), 'missing feedback')
    mae = None if total < 442 else float(np.mean([abs(frames[i]['strain']-cfg['target']) for i in (355, 426)]))
    return dict(limited=limit_log, slowed=relaxed, final_pull_mm=pull, late_mae=mae,
                review_7_pull_mm=frames[355]['pull_mm'], review_7_strain=frames[355]['strain'])


def fourth(d, nodes, v):
    active = [i for i, f in enumerate(d['monitor']) if f['stage'] == 'active']
    a, b, c = active[355], active[370], active[373]
    material = (nodes[:, 8, 11]+nodes[:, 9, 12])/2-.0001*v
    drift = np.linalg.norm(material[a:b+4]-material[a], axis=1)*1000
    exceeded = np.flatnonzero(drift >= .050)
    report = dict(before_open_mm=float(drift[15]), after_open_mm=float(drift[18]),
                  first_exceeded_step=356+int(exceeded[0]) if len(exceeded) else None,
                  normal_drift_mm=float((material[c]-material[a])@np.cross(d['inward'], v)*1000))
    if d['phase'] != 'align_9':
        aim = d['multipoint']['aims'][-1]
        require(aim['row'] == 9 and aim['opening_frame'] == c, 'wrong fourth observation')
        report.update(residual_mm=aim['residual_mm'], tip_error_mm=aim['tip_error_mm'])
    return report


def stop(folder, d, nodes, tcp, u, v, centre, r):
    require(not d['passed'] and r['closures'] == 3 and (d['phase'], d['error']) in
            [('align_9', 'stale before advance'), ('advance_9', 'stale target at closure')], 'unverified stop')
    r['history'] = initial.screen.prefix_support(d, nodes, tcp, u, v, centre)
    if d['phase'] == 'advance_9' and not d['multipoint']['aims'][-1]['refreshed']:
        r['stop'] = parent.unmodified_stop(folder, d, nodes, v)
    else:
        r['stop'] = initial.screen.stop_damage(folder, d, nodes, v)
    r['aim'] = d['multipoint']['aims']


def score(folder, batch, pin, reference, archive):
    d = initial.registration(folder, batch, pin)
    name, slot = folder.name, d['placement']
    source, group = slot['source'], slot['group']
    base_offset = round(slot['offset_mm']-slot['perturb_mm'], 9)
    previous.check_offset(dict(d, placement=dict(offset_mm=base_offset)))
    prev = reference.get(source)
    nodes, tcp, u, v = initial.entry(folder, d)
    reserve = entry_margin(folder, d, u, v)
    if prev:
        match_entry(folder, archive, source, prev)
    prefix = old.prefix(folder, d, nodes, tcp)
    if prev and prev['placement_mm'] == d['placement']['offset_mm'] and 'reseat' not in d['setup']:
        require(prefix == prev['prefix'], 'different preparation with unchanged inputs')
    grip = d['grip']
    r = dict(name=name, source=source, group=group, variant=slot['variant'], fault=d['slot']['fault'], layer_mm=1000*grip['layer_m'],
             friction=grip['friction'], depth_mm=grip['arms']['psm1']['depth_mm'],
             offset_v_mm=d['slot'].get('offset_v_mm'), placement_mm=d['placement']['offset_mm'],
             psm1_shift_mm=grip['arms']['psm1']['shift_mm'], psm3_shift_mm=grip['arms']['psm3']['shift_mm'],
             outcome=d['outcome'], phase=d['phase'], rejection=d.get('error'), completed=d['passed'],
             prefix=prefix, support_sha256=d['support_sha256'], centre_sha256=d['centre_sha256'],
             result_sha256=sha(folder/'result.json'), protocol_sha256=sha(folder/'protocol.json'),
             previous_released=prev['released'] if prev else None,
             previous_both=prev['both_pass'] if prev else None,
             replicated=bool(prev and prev['support_sha256'] == d['support_sha256']),
             closures=len(d['tissue']['cut_events']), initial_grip=False, physical_recovery=None,
             primary=None, signal_hit=False, released=False, pre_pass=False, continuous_pass=False, both_pass=False)
    r.update(**reserve, reserve_pass=False)
    r['setup'] = setup_replay(folder, d, nodes, tcp, u, v, reserve)
    effective = dict(d, grip=d['effective_grip'])
    loaded, r['initial'] = grid.initial_support(folder, effective)
    if not loaded:
        old.preload_stop(folder, effective, r, nodes, tcp, u, v)
        return r
    require(r['setup']['accepted'] and prefix['steps'] == START
            and np.allclose(u, d['inward'], rtol=0, atol=1e-12), 'unverified setup')
    r['initial_grip'] = True
    pre = initial.initial_window(folder, d, nodes, tcp, u, v, START)
    for arm in ARMS:
        first = pre[arm]['first_below_two']
        require(first is None or first > 128, 'preload interlock bypassed')
    r.update(pre=pre, pre_pass=all(pre[a]['min_deep'] >= 2 for a in ARMS))
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    signals = mp.alarm_flags(d)
    trace = old.depth_trace(d, nodes, u, v)
    active_grip = parent.check_reentry(folder, d, batch, nodes, u, v, trace)
    current = dict(d, grip=active_grip)
    challenge = grid.check_challenge(current, nodes, tcp, v)
    samples = audit.deep_samples(d, nodes, tcp, u, v)
    if d['slot']['fault'] == 'nominal':
        require(not signals and not d['events'] and not challenge and d['passed'], 'false alarm')
    else:
        require(challenge and len(signals) == 1 and signals[0]['frame'] == START
                and signals[0]['arm'] == challenge['arm'], 'incorrect alarm')
        expected = d['recovery']['scenarios'][name]['expected']
        restored = stops.physical_pause(folder, current, challenge, nodes, tcp, rest, u, v)
        require(restored, 'incomplete physical pause')
        r.update(primary=challenge['alarm'], physical_recovery=restored, signal_hit=signals[0]['signals'][expected],
                 pause_support=parent.support_during_pause(folder, d, nodes, tcp, samples))
        if challenge['detected']:
            replayed = grid.recovery(folder, current, challenge, nodes, tcp, rest, u, v)
            require(replayed == restored, 'recovery mismatch')
    hold = mp.hold_window(folder, d, nodes, tcp, u, v)
    parent.second_depth(folder, d, nodes, u, v, pre, hold)
    start = hold['start_frame']
    for a in ARMS:
        require(hold[a]['min_deep'] == min(len(x[a]) for x in samples[start:]), 'wrong deep count')
        hold[a]['second_margin_mm'] = audit.second_margin(samples[start:], a)
    r.update(hold=hold, alarms=signals, plan=d['multipoint'].get('plan'), contact_depths=trace)
    r['feedback'] = feedback(current, centre, rest, u, samples)
    r['fourth'] = fourth(d, nodes, v)
    if d['phase'] != 'complete':
        stop(folder, current, nodes, tcp, u, v, centre, r)
        return r
    require(d['passed'] == bool(not challenge or challenge['detected'] and r['signal_hit']), 'primary score mismatch')
    if not d['passed']:
        require(d['error'] == ('incorrect alarm or incomplete recovery' if r['signal_hit']
                             else 'missed expected signal'), 'unexplained rejection')
    r['history'] = prior.replay(current, nodes, tcp, u, v, centre)
    r['mechanics'] = prior.damage(folder, current)
    r['aim'] = previous.check_aim(d, nodes, v)
    post = (not challenge or r['signal_hit']) and all(hold[a]['min_deep'] >= 2 for a in ARMS)
    r.update(released=True, continuous_pass=post, both_pass=post and r['pre_pass'])
    r['reserve_pass'] = r['both_pass'] and pre['psm1']['second_margin_mm'] >= .05
    return r


def match_rate(root, slow, fast):
    require(slow['prefix'] == fast['prefix'] and slow['setup'] == fast['setup'], 'different entry before rate test')
    earliest = slow['feedback']['slowed']
    if not earliest:
        require(slow['support_sha256'] == fast['support_sha256'], 'different trajectory without intervention')
        return None
    k = earliest[0]
    require(k in (351, 354), 'unexpected rate intervention time')
    counts = []
    for r in (slow, fast):
        d = read(root/r['name']/'result.json')
        active = [i for i, f in enumerate(d['monitor']) if f['stage'] == 'active']
        counts.append(active[k-1]+1)
    require(counts[0] == counts[1], 'unmatched pause lengths')
    with np.load(root/slow['name']/'support.npz', allow_pickle=False) as a, np.load(
            root/fast['name']/'support.npz', allow_pickle=False) as b:
        require(all(np.array_equal(a[key][:counts[0]], b[key][:counts[0]]) for key in ('nodes', 'tcp')),
                'different material or tool motion before first rate decision')
    return k


def tally(rows):
    require(len(rows) == 4 and len({r['source'] for r in rows}) == 4, 'wrong denominator')
    for r in rows:
        require(r['reserve_pass'] == (r['both_pass'] and r['pre']['psm1']['second_margin_mm'] >= .05),
                'incorrect reserve claim')
        if r['reserve_pass']:
            require(max(r['fourth'][k] for k in ('after_open_mm', 'residual_mm', 'tip_error_mm')) < .050,
                    'unverified aim')
    result = parent.tally(rows)
    result.update(reserve_corrections=sum(r['reserve_correction'] for r in rows),
                  rate_changes=sum(bool(r['feedback']['slowed']) for r in rows),
                  reserve_pass=sum(r['reserve_pass'] for r in rows),
                  minimum_margin_mm=min(r['pre']['psm1']['second_margin_mm'] for r in rows),
                  worst_open_mm=max(r['fourth']['after_open_mm'] for r in rows))
    return result


def check_slots(rows, batch):
    """Cross-check the portable score table against the registered slots and reference."""
    require(len(rows) == len(batch['cases']) and {r['name'] for r in rows} == set(batch['cases']), 'grid')
    reference = {r['name']: r for r in read(run.REFERENCE)['cases']}
    for r in rows:
        n = r['name']
        slot, placement = batch['cases'][n], batch['placements'][n]
        prev = reference.get(placement['source'])
        require(all(r[k] == placement[k] for k in ('source', 'variant', 'group'))
                and r['placement_mm'] == placement['offset_mm']
                and r['fault'] == slot['fault'] and r['offset_v_mm'] == slot.get('offset_v_mm')
                and r['replicated'] == bool(prev and r['support_sha256'] == prev['support_sha256']),
                'mismatched slot or reproduction')
        points = r['setup']['deep_observations'][0]['ids']['psm1']
        second = r['entry_second_mm']
        weak = second is not None and second < .1*r['layer_mm']
        reposition, slow = placement['flags']
        require((second is None) == (len(points) < 2)
                and (second is None or 0 < second < .5*r['layer_mm'])
                and r['marginal'] == weak and r['reserve_correction'] == (weak and reposition)
                and r['rate_active'] == (weak and slow)
                and (not r['reserve_correction'] or r['setup']['reseated'])
                and (not r['feedback']['slowed'] or r['rate_active'])
                and r['feedback']['slowed'] in ([], [351], [354], [351, 354]), 'incorrect intervention')
        require(r['released'] == (r['phase'] == 'complete') and r['closures'] == 3+int(r['released'])
                and r['completed'] == (r['outcome'] == 'completed')
                and r['completed'] == (r['released'] and r['rejection'] is None), 'invalid closure record')
        f = r['fourth']
        require(0 <= f['after_open_mm'] and (f['after_open_mm'] >= .050) == (r['phase'] == 'align_9'),
                'incorrect pre-advance decision')
        if r['released']:
            require(all(0 <= f[k] < .05 and f[k] == r['aim'][-1][k]
                        for k in ('residual_mm', 'tip_error_mm')), 'unverified closure')
        else:
            require(r['phase'] in ('align_9', 'advance_9') and r['stop']['row'] == 9
                    and abs(r['stop']['after_open_mm']-f['after_open_mm']) < 1e-10, 'unverified refusal')


def summarize(rows, batch, root=None):
    check_slots(rows, batch)
    factorial = batch['stage'] == 'factorial'
    modes = batch['reserve_study']['modes']
    keys = list(modes) if factorial else ['near', 'fresh']
    controls = [r for r in rows if r['group'] == 'control']
    require(len(controls) == 4 and all(r['replicated'] and r['completed'] and r['released'] for r in controls),
            'unmatched control')
    groups = {k: [r for r in rows if r['group'] == k] for k in keys}
    results = {}
    for key, cases in groups.items():
        results[key] = tally(cases)
        pairs = {}
        for r in cases:
            name, sign = r['source'].rsplit('_', 1)
            pairs.setdefault(name, {})[sign] = r
        require(len(pairs) == 2 and all(set(v) == {'plus', 'minus'} for v in pairs.values()), 'missing direction')
        for pair in pairs.values():
            a, b = pair['plus'], pair['minus']
            require(a['offset_v_mm'] == -b['offset_v_mm'] > 0 and a['prefix'] == b['prefix']
                    and a['setup'] == b['setup'], 'unmatched signed preparation')
    if not factorial:
        return dict(reproduced=4, selected=rows[0]['variant'], groups=results,
                    targets={k: value['reserve_pass'] == 4 for k, value in results.items()})
    require(all(r['replicated'] for r in groups['baseline']), 'unmatched parent baseline')
    matched = {}
    for slow, fast in [('rate', 'baseline'), ('combined', 'reserve')]:
        refs = {r['source']: r for r in groups[fast]}
        for r in groups[slow]:
            other = refs[r['source']]
            if root is not None:
                matched[r['name']] = match_rate(root, r, other)
            else:
                # Receipt consistency only. Raw arrays are required in verify().
                require(r['prefix'] == other['prefix'] and r['setup'] == other['setup'], 'entry differs')
                steps = r['feedback']['slowed']
                require(steps or r['support_sha256'] == other['support_sha256'], 'unexplained rate difference')
                matched[r['name']] = steps[0] if steps else None
    selected = run.select(rows, modes)
    return dict(reproduced=8, matched_rate_steps=matched, selected=selected, groups=results,
                targets={k: value['reserve_pass'] == 4 for k, value in results.items()})


def verify(root, archive, evidence=None):
    batch = run.manifest(evidence)
    _, pin = initial.sources(root, batch)
    ref = read(run.REFERENCE)
    require(ref['verifier_sha256'] == sha(Path(previous.__file__)), 'parent verifier drift')
    if evidence is not None:
        development = read(evidence)
        require(development['verifier_sha256'] == sha(Path(__file__))
                and development['parent_sha256'] == sha(run.REFERENCE), 'development verifier drift')
        recomputed = summarize(development['cases'], run.manifest())
        require(all(development[k] == value for k, value in recomputed.items()), 'development tally mismatch')
    reference = {r['name']: r for r in ref['cases']}
    rows = [score(root/name, batch, pin, reference, archive) for name in batch['cases']]
    diagnostics = dict(archive_entry=archive_scope(archive, reference)) if evidence is None else {}
    return dict(id=batch['reserve_study']['id'], stage=batch['stage'], parent_sha256=sha(run.REFERENCE),
                batch_sha256=pin, development_sha256=batch.get('development_sha256'),
                verifier_sha256=sha(Path(__file__)), evidence_verified=True,
                **summarize(rows, batch, root), **diagnostics, cases=rows)


def flat_row(r):
    row = previous.flat_row(r)
    row.update(source=r['source'], variant=r['variant'], entry_second_mm=r['entry_second_mm'],
               marginal=r['marginal'], reserve_correction=r['reserve_correction'],
               slowed_steps=' '.join(map(str, r['feedback']['slowed'])), reserve_pass=r['reserve_pass'],
               review_7_pull_mm=r['feedback']['review_7_pull_mm'], review_7_strain=r['feedback']['review_7_strain'])
    for key in ('before_open_mm', 'after_open_mm', 'normal_drift_mm', 'first_exceeded_step'):
        row[key] = r['fourth'][key]
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--development', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.archive, args.development)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run.base.write(args.out, report)
    if args.csv:
        entries = [flat_row(r) for r in report['cases']]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
    print({key: report[key] for key in ('stage', 'selected', 'reproduced', 'targets', 'batch_sha256')})
