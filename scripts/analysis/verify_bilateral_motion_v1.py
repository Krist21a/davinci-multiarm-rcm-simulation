"""Replay the Phase 2.14 command history from verified contact, kinematic and material records."""
import argparse
import csv
from pathlib import Path

import numpy as np

import verify_bilateral_transfer_v1 as transfer
import verify_bilateral_reserve_v1 as reserve
import verify_bilateral_reserve_guard_v1 as veto
from verify_bilateral_reseat_v1 import (ARMS, START, audit, grid, initial, mp, old,
                                        parent, prior, read, require, sha, stops)
import verify_bilateral_reseat_v1 as previous
import run_bilateral_motion_v1 as run


def rate(d, item, support, resumed, frame):
    cfg = d['control']
    for arm in ARMS:
        ids = item['deep'][arm]
        require([c['node'] for c in ids] == [i for i, _ in support[arm]]
                and all(abs(c['margin_mm']-x) < 1e-8 for c, (_, x) in zip(ids, support[arm])),
                'changed feedback support')
    pull, strain = frame['pull_mm'], frame['strain']
    negative = strain-cfg['target'] > cfg['deadband']
    ceiling = .025
    if d['setup']['actions'] and frame['closures'] == 3 and pull <= .1 and negative:
        if frame['tick'] == 22:
            ceiling = .0125
        if frame['tick'] in (25, 28):
            ceiling = .005
    require(item['taper_mm'] == ceiling and not d['reserve']['rate_active'], 'unregistered taper')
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
        if item['taper_mm'] < .025:
            relaxed.append(k+1)
        cursor += 1
    require(cursor == len(d['decisions']) == (20 if total == 442 else 15), 'missing feedback')
    mae = None if total < 442 else float(np.mean([abs(frames[i]['strain']-cfg['target']) for i in (355, 426)]))
    return dict(limited=limit_log, slowed=relaxed, final_pull_mm=pull, late_mae=mae,
                review_7_pull_mm=frames[355]['pull_mm'], review_7_strain=frames[355]['strain'])


def fourth(d, nodes, v):
    f = reserve.fourth(d, nodes, v)
    indices = [k for k, rec in enumerate(d['monitor']) if rec['stage'] == 'active'][355:374]
    material = (nodes[indices, 8, 11]+nodes[indices, 9, 12])/2-.0001*v
    drift = np.linalg.norm(material-material[0], axis=1)*1000
    expected = veto.classify(drift.tolist())
    require(d['approach_guard'] == expected and expected['veto'] == (d['phase'] == 'align_9'),
            'fourth advance without clearance')
    return dict(f, peak_mm=float(drift.max()), trajectory_mm=drift.tolist())


def stop(folder, d, nodes, tcp, u, v, centre, r):
    if d['phase'] == 'advance_9':
        return reserve.stop(folder, d, nodes, tcp, u, v, centre, r)
    require(not d['passed'] and r['closures'] == 3 and d['phase'] == 'align_9'
            and d['error'] == 'fourth alignment exceeded drift limit', 'unverified stop')
    r['history'] = initial.screen.prefix_support(d, nodes, tcp, u, v, centre)
    stats = d['tissue']
    r['aim'] = d['multipoint']['aims']
    require(len(d['moves']) == 14 and all(m['accepted'] for m in d['moves'])
            and d['moves'][-1]['closed'] and len(r['aim']) == 3 and len(d['room_mm']) == 3
            and min(d['room_mm']) > 0 and 'ready' not in d['checkpoints']
            and not any(s.startswith('release') for s in d['checkpoints'])
            and stats['cut']+stats['seam_releases'] == 14 and not stats['torn']
            and all(e['arm'] == 'psm2' and e['constraints'] > 0 for e in stats['cut_events'])
            and sum(e['constraints'] for e in stats['cut_events']) == stats['cut']
            and not (folder/'edges_9.json').exists() and read(folder/'edges_7.json') == read(folder/'final.json'),
            'unexpected fourth motion or damage')
    baseline = prior.parent.DamageBaseline(read(folder/'uncut.json'))
    fk = run.base.CutterFK(**{k: np.asarray(x) if isinstance(x, list) else x
                             for k, x in read(run.base.FK)['calibration'].items()})
    frames = [f['phase'] for f in d['tracking']]
    active = [k for k, obs in enumerate(d['monitor']) if obs['stage'] == 'active']
    for j, row in enumerate((3, 5, 7, 9)):
        start = active[frames.index('align_'+str(row))]-1
        point = (nodes[:, row-1, 11]+nodes[:, row, 12])/2-.0001*v
        begin = d['moves'][1+4*j]
        limit = d['protocol']['max_advance_mm'][j]
        require(begin['closed'] and np.linalg.norm(fk.pose(begin['q'])[:, 3]-(point[start]-.001*limit*v)) <= 1e-6,
                'wrong approach')
        if row == 9:
            require(start+18 == len(nodes)-1, 'stop time')
            break
        prior.parent.check_table(baseline, read(folder/f'edges_{row}.json'), row)
        b = start+(33 if j == 0 else 18)
        rec = r['aim'][j]
        require((rec['row'], rec['opening_frame'], rec['closure_frame']) == (row, b, b+15), 'closure time')
        target = mp.check_endpoint(point[[start, b-3, b, b+15]], v, limit, rec)
        move = d['moves'][2+4*j]
        tip = fk.pose(move['q'])[:, 3]
        require(not move['closed'] and np.linalg.norm(tip-target) <= 1e-6
                and np.linalg.norm(tip-rec['tip_m']) <= 1e-5, 'cutter tip mismatch')
    r['stop'] = dict(row=9, **r['fourth'])


def score(folder, batch, pin, *, check_aim=previous.check_aim):
    require(batch['stage'] != 'motion' or check_aim is previous.check_aim, 'wrong v1 endpoint verifier')
    d = initial.registration(folder, batch, pin)
    name, slot = folder.name, d['placement']
    source, group = slot['source'], slot['group']
    base_offset = round(slot['offset_mm']-slot['perturb_mm'], 9)
    previous.check_offset(dict(d, placement=dict(offset_mm=base_offset)))
    nodes, tcp, u, v = initial.entry(folder, d)
    decision = transfer.support_decision(folder, d, nodes, u, v)
    prefix = old.prefix(folder, d, nodes, tcp)
    grip = d['grip']
    r = dict(name=name, source=source, group=group, variant=slot['variant'], fault=d['slot']['fault'], layer_mm=1000*grip['layer_m'],
             friction=grip['friction'], depth_mm=grip['arms']['psm1']['depth_mm'],
             offset_v_mm=d['slot'].get('offset_v_mm'), placement_mm=d['placement']['offset_mm'],
             psm1_shift_mm=grip['arms']['psm1']['shift_mm'], psm3_shift_mm=grip['arms']['psm3']['shift_mm'],
             outcome=d['outcome'], phase=d['phase'], rejection=d.get('error'), completed=d['passed'],
             prefix=prefix, support_sha256=d['support_sha256'], centre_sha256=d['centre_sha256'],
             result_sha256=sha(folder/'result.json'), protocol_sha256=sha(folder/'protocol.json'),
             previous_released=None, previous_both=None, replicated=False, closures=len(d['tissue']['cut_events']), initial_grip=False, physical_recovery=None,
             primary=None, signal_hit=False, released=False, pre_pass=False, continuous_pass=False, both_pass=False)
    r.update(**decision, reserve_pass=False)
    r['setup'] = transfer.setup_replay(folder, d, nodes, tcp, u, v, decision)
    effective = dict(d, grip=d['effective_grip'])
    loaded, r['initial'] = grid.initial_support(folder, effective)
    if not loaded:
        old.preload_stop(folder, effective, r, nodes, tcp, u, v)
        return r
    require(r['setup']['accepted'] and prefix['steps'] == START
            and np.allclose(u, d['inward'], rtol=0, atol=1e-12), 'unverified setup')
    r['initial_grip'] = True
    r['transfer_mm'] = {arm: values[-1] for arm, values in transfer.transport_curve(folder, d, nodes, u).items()}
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
    r['aim'] = check_aim(d, nodes, v)
    post = (not challenge or r['signal_hit']) and all(hold[a]['min_deep'] >= 2 for a in ARMS)
    r.update(released=True, continuous_pass=post, both_pass=post and r['pre_pass'])
    r['reserve_pass'] = (r['completed'] and r['both_pass'] and pre['psm1']['second_margin_mm'] >= .05
                         and (not challenge or r['pause_support']['min_deep'] >= 2))
    return r


def compare(folder, row, refs, pilot_refs, archive, pilot):
    """Match complete paired histories through the first changed control, including its observation."""
    name = row['name']
    source, directory = refs[name]
    source_dir = archive/directory/source['name']
    previous_data = reserve.verified_archive(source_dir, source)
    for arm in ARMS:
        snap = f'{arm}_entry.npz'
        require(sha(folder/snap) == sha(source_dir/snap), 'different initial closure')
    row.update(previous_both=source['both_pass'], previous_released=source['released'],
               replicated=row['support_sha256'] == source['support_sha256'])
    prior_name = name if name in pilot_refs else name.removesuffix('_minus')+'_plus'
    if prior_name in pilot_refs:
        previous_preload = pilot/prior_name/'support.npz'
        require(sha(previous_preload) == pilot_refs[prior_name]['support_sha256'], 'wrong pilot')
        with np.load(folder/'support.npz', allow_pickle=False) as x, np.load(previous_preload, allow_pickle=False) as y:
            require(all(np.array_equal(x[k][:128], y[k]) for k in ('nodes', 'tcp')), 'different accepted preload')
        row['matched_preload'] = prior_name
    if row['warning'] or row['recenter']:
        require('matched_preload' in row, 'new preparation without pilot')
        row['paired_steps'] = 0
        return
    require(source['prefix'] == row['prefix'], 'pre-challenge drift')
    steps = row['feedback']['slowed']
    if not steps:
        require(row['replicated'], 'trajectory changed without intervention')
        row['paired_steps'] = row['history']['active_steps']
        return
    k = steps[0]
    require(k in (348, 351, 354), 'unexpected onset of unloading')
    data = read(folder/'result.json')
    counts = [[i for i, f in enumerate(d['monitor']) if f['stage'] == 'active'][k-1]+1
              for d in (data, previous_data)]
    require(counts[0] == counts[1], 'different pause lengths')
    with np.load(folder/'support.npz', allow_pickle=False) as x, np.load(
            source_dir/'support.npz', allow_pickle=False) as y:
        require(all(np.array_equal(x[key][:counts[0]], y[key][:counts[0]]) for key in ('nodes', 'tcp')),
                'trajectory mismatch before unloading')
    row['paired_steps'] = k


def valid_row(r):
    """Retain stops in every denominator. Only physical completions can earn a pass."""
    if r['phase'] == 'preload':
        require(not r['released'] and not r['closures'] and not r['reserve_pass'], 'preload credit')
        return False
    f = r['fourth']
    values = f['trajectory_mm']
    require(veto.classify(values)['veto'] == (r['phase'] == 'align_9') and max(values) == f['peak_mm']
            and values[-1] == f['after_open_mm'] and values[15] == f['before_open_mm'], 'invalid drift history')
    require(r['closures'] == 3+int(r['released']) and r['released'] == (r['phase'] == 'complete')
            and r['completed'] == (r['outcome'] == 'completed') and (not r['completed'] or r['released']),
            'completion mismatch')
    if r['released']:
        require(all(0 <= f[key] < .05 and f[key] == r['aim'][-1][key]
                    for key in ('residual_mm', 'tip_error_mm')), 'unverified closure')
    ok = (r['completed'] and r['released'] and r['initial_grip'] and r['pre']['frames'] == START+1
          and min(r['transfer_mm'].values()) >= .16 and r['pre']['psm1']['second_margin_mm'] >= .05
          and all(r[window][arm]['min_deep'] >= 2 for arm in ARMS for window in ('pre', 'hold'))
          and (r['fault'] == 'nominal' or r['physical_recovery'] and r['signal_hit']
               and r['primary'] == 'slip' and r['pause_support']['min_deep'] >= 2))
    require(ok == r['reserve_pass'], 'unverified motion score')
    return ok


def summarize(rows, batch):
    require(len(rows) == len(batch['cases']) and {r['name'] for r in rows} == set(batch['cases']), 'grid')
    cases = {r['name']: r for r in rows}
    passed = {}
    for name, row in cases.items():
        slot = batch['cases'][name]
        require(row['fault'] == slot['fault'] and row['offset_v_mm'] == slot.get('offset_v_mm')
                and row['placement_mm'] == batch['placements'][name]['offset_mm'], 'slot changed')
        passed[name] = valid_row(row)
    controls = batch['motion']['controls']
    pairs = {}
    for key in batch['motion']['groups']:
        x, y = (cases[key+'_'+s] for s in ('plus', 'minus'))
        require(x['prefix'] == y['prefix'] and x['setup'] == y['setup']
                and x['offset_v_mm'] == -y['offset_v_mm'] > 0, 'unmatched pair')
        pairs[key] = int(passed[x['name']])+int(passed[y['name']])
    challenged = [r for r in rows if r['name'] not in controls]
    result = parent.tally(challenged)
    result.update(qualified=sum(pairs.values()), by_pair=pairs)
    return dict(challenge=result, controls=sum(passed[n] for n in controls),
                matched_preloads=sum('matched_preload' in r for r in rows),
                matched_before_taper=sum(r['paired_steps'] in (348, 351, 354) for r in rows),
                replicated=sum(r['replicated'] for r in rows),
                rejected=[n for n in cases if not passed[n]], target_met=all(passed.values()))


def verify(root, archive, pilot):
    batch = run.manifest()
    _, pin = initial.sources(root, batch)
    require(sha(Path(transfer.__file__)) == batch['motion']['transfer_verifier_sha256'], 'transfer verifier drift')
    refs = {}
    for report, directory in ((run.study.RESULT, 'factorial01'), (run.guard.STRESS, 'stress01')):
        for r in read(report)['cases']:
            if directory == 'stress01' or r['group'] == 'reserve':
                refs[r['source']] = r, directory
    pilot_refs = {r['name']: r for r in read(run.transfer.RESULT)['cases']}
    rows = []
    for name in batch['cases']:
        row = score(root/name, batch, pin)
        compare(root/name, row, refs, pilot_refs, archive, pilot)
        rows.append(row)
    return dict(id=batch['motion']['id'], verifier_sha256=sha(Path(__file__)), evidence_verified=True,
                batch_sha256=pin, **summarize(rows, batch), cases=rows)


def flat_row(r):
    row = reserve.flat_row(r)
    row.update(recenter=r['recenter'], warning=r['warning'], peak_mm=r['fourth']['peak_mm'],
               qualified=r['reserve_pass'], matched_preload=r.get('matched_preload'), paired_steps=r.get('paired_steps'))
    return row


def write_report(args, report):
    entries = [flat_row(r) for r in report['cases']]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    run.base.write(args.out, report)
    with args.csv.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    for key in ('archive', 'pilot', 'out', 'csv'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.archive, args.pilot)
    write_report(args, report)
    print({k: report[k] for k in ('controls', 'challenge', 'target_met', 'rejected')})
