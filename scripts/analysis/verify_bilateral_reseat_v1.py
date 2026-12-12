"""Independent reconstruction of the pre-probe reposition, support intervals and fourth aim."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np

import verify_bilateral_initial_cut_v1 as parent
from verify_bilateral_initial_cut_v1 import (ARMS, START, audit, grid, initial, mp, old, original,
                                            prior, read, require, sha, stops)
import run_bilateral_reseat_v1 as run


def check_offset(d):
    grip = d['grip']
    depth = grip['arms']['psm1']['depth_mm']
    thin = min(max((.55-grip['layer_m']*1000)/.05, 0.), 1.)
    deep = min(max((depth-3.4)/.2, 0.), 1.)
    offset = -.1*thin*(1-deep)-(.25+.05*thin)*deep
    require(abs(offset-d['placement']['offset_mm']) < 1e-9, 'placement interpolation')


def observed(folder, d, stage, u, v):
    result = {}
    first = None
    for arm, sign in ARMS.items():
        info, flat, _ = grid.snapshot(folder, d, stage, arm)
        require(info['count'] >= 3 and (first is None or np.array_equal(flat, first)), 'closure support')
        first = flat
        ids = [c['node'] for c in d['checkpoints'][stage]['contacts'][arm]]
        edge = flat.reshape(14, 24, 3)[:, 0 if sign == 1 else -1]
        depths = prior.parent.audit.edge_depths(edge, flat[ids], sign*u, v)
        result[arm] = sorted(i for i, depth in zip(ids, depths) if depth >= 2.5)
    return dict(stage=stage, ids=result)


def project(path, delta, layer):
    """Barycentric surface heights, independent of the controller's world ray tests."""
    with np.load(path, allow_pickle=False) as z:
        pose, u, v = z['tcp'], z['u'], z['v']
        edge, points = z['nodes'][::24], z['nodes'][:13*24]
        stations = points@v
        ok = np.flatnonzero((stations >= edge[0]@v) & (stations <= edge[-1]@v))
        depths = prior.parent.audit.edge_depths(edge, points[ok], u, v)
        ids = ok[depths >= 2.5]
        local = (points[ids]-pose[:, 3]-.001*delta)@pose[:, :3]
        hi, lo = [mp.projected_surface((z[key]-pose[:, 3])@pose[:, :3], z[key+'_faces'], local, sign)
                  for key, sign in zip(mp.run.grip.FACES, (1, -1))]
    y = local[:, 1]
    return ids[(hi > lo) & (hi-lo < layer) & (y <= hi+layer/2) & (y >= lo-layer/2)].tolist()


def match_entry(folder, archive, previous):
    source = archive/folder.name
    path = source/'support.npz'
    require(sha(path) == previous['support_sha256'] and sha(source/'result.json') == previous['result_sha256'],
            'unverified old trajectory')
    with np.load(path, allow_pickle=False) as z:
        prefix = old.prefix(source, read(source/'result.json'), z['nodes'], z['tcp'])
    require(prefix == previous['prefix'], 'altered earlier setup files')
    for arm in ARMS:
        filename = arm+'_entry.npz'
        require(sha(source/filename) == sha(folder/filename), 'different initial jaw evidence')


def check_reseat(folder, d, nodes, tcp, u, v):
    setup = d['setup']
    arm, other = 'psm1', 'psm3'
    cfg = d['grip']['arms'][arm]
    diff = (3.2-cfg['depth_mm'])*u+(1.4-cfg['shift_mm'])*v
    length = float(np.linalg.norm(diff))
    require(0 < length <= .7+1e-10 and d['adaptation']['depth_retries'] == 1, 'repositioning budget')
    ids = project(folder/'psm1_entry.npz', diff, d['grip']['layer_m'])
    require(len(ids) >= 2 and setup['reseat'] == dict(depth_mm=3.2, shift_mm=1.4,
            delta_mm=diff.tolist(), projected_ids=ids), 'unsupported correction plan')
    event = dict(kind='reseat', arm=arm, start=0, end=14, previous=cfg['depth_mm'], target=3.2,
                 previous_shift=cfg['shift_mm'], target_shift=1.4)
    require(setup['actions'] == [event] and len(setup['probes']) == 1
            and 'support' not in setup and 'rejected_probe' not in setup, 'unverified extra action')
    current = deepcopy(d['grip'])
    for a, param in current['arms'].items():
        param['close_rad'] = original.policy.thickness_angle(d['adaptation'], param['close_rad'], current['layer_m'])
        reduction = d['grip']['arms'][a]['close_rad']-param['close_rad']
        for stage in ('entry', 'candidate_0'):
            original.verify_angle(original.relative_mesh(folder.parent/'nominal', a, 'entry'),
                                  original.relative_mesh(folder, a, stage), reduction)
    current['arms'][arm].update(depth_mm=3.2, shift_mm=1.4)
    require(d['effective_grip'] == current, 'different grasp after correction')
    ready = read(run.ROOT/'config/task/m5_v3_frozen_fixture_v1.json')['ready_q']
    entry = d['checkpoints']['entry']
    original.confirm_hold(entry, ready)
    frames = setup['steps']
    require([s['stage'] for s in frames] == ['open']*2+['advance']*4+['close']*8, 'wrong retry sequence')
    origins = {}
    for a in ARMS:
        with np.load(folder/f'{a}_entry.npz', allow_pickle=False) as z:
            origins[a] = z['tcp'][:, 3]
    with np.load(folder/'setup.npz', allow_pickle=False) as z:
        xyz, tools = z['nodes'], z['tcp']
        require(xyz.shape == (14, 14, 24, 3) and tools.shape == (14, 2, 3, 4)
                and np.array_equal(z['u'], u) and np.array_equal(z['v'], v), 'retry sidecar')
    ref = prior.monitor.reference(entry['contacts'][other])
    retained = set(ref)
    angles = [current['open_rad']]*6+list(np.repeat([.035, .020, .016, current['arms'][arm]['close_rad']], 2))
    for k, frame in enumerate(frames):
        original.confirm_hold(frame, ready)
        require(frame['arm'] == arm and abs(frame['t']-entry['t']-.05*(k+1)) < 1e-8, 'retry timing')
        for a, angle in ((arm, angles[k]), (other, current['arms'][other]['close_rad'])):
            require(len(frame['angles'][a]) == 2 and np.allclose(frame['angles'][a], angle, rtol=0, atol=1e-6),
                    'wrong retry aperture')
        require(k >= 6 or not frame['contacts'][arm], 'loaded movement')
        expected = .001*min(1., (k//2)/2)*diff
        require(np.linalg.norm(tools[k, 0, :, 3]-origins[arm]-expected) < 1e-5
                and np.linalg.norm(tools[k, 1, :, 3]-origins[other]) < 1e-5, 'incorrect retry pose')
        h = prior.monitor.measure(xyz[k], tools[k, 1], frame['contacts'][other], ref, retained, -u, v, -1,
                                  current['layer_m'], 3, 2.5, .15)
        require(h['state'] == 'stable', 'support lost during retry')
        retained.intersection_update(h['retained'])
    candidate = d['checkpoints']['candidate_0']
    require(candidate['contacts'] == frames[-1]['contacts'] and abs(candidate['t']-frames[-1]['t']) < 1e-8
            and d['checkpoints']['closed'] == candidate, 'accepted candidate mismatch')
    mesh = {}
    for j, a in enumerate(ARMS):
        path = folder/f'{a}_candidate_0.npz'
        with np.load(path, allow_pickle=False) as z:
            require(np.array_equal(z['nodes'], xyz[-1].reshape(-1, 3)) and np.array_equal(z['tcp'], tools[-1, j])
                    and sha(path) == sha(folder/f'{a}_closed.npz'), 'incorrect promoted geometry')
            mesh[a] = z['nodes'], z['tcp'][:, 3]
    moved = original.verify_probe(d, 'candidate_0', mesh, d['monitor'], nodes, tcp, u, v)
    probe = setup['probes'][0]
    require(probe['name'] == 'candidate_0' and probe['deficient'] is None and min(moved.values()) >= .04
            and all(abs(probe['moved_mm'][a]-moved[a]) < 1e-9 for a in ARMS), 'wrong probe transfer')
    return dict(accepted=True, actions=[event], extra_steps=14, settings=current['arms'], probes=[probe],
                projected_ids=ids, travel_mm=length, retained_support=sorted(retained))


def setup_replay(folder, d, nodes, tcp, u, v, previous, archive):
    setup = d['setup']
    observations = [observed(folder, d, stage, u, v) for stage in ['entry']+[p['name'] for p in setup['probes']]]
    require(observations == setup['deep_observations'] and len(observations) >= 2
            and all(min(map(len, x['ids'].values())) >= 2 for x in observations[1:]), 'false pre-probe claim')
    counts = {a: len(ids) for a, ids in observations[0]['ids'].items()}
    reseat = counts['psm1'] == 1 and counts['psm3'] >= 2
    require(('reseat' in setup) == reseat, 'incorrect correction trigger')
    if previous and previous['placement_mm'] == d['placement']['offset_mm']:
        match_entry(folder, archive, previous)
    if reseat:
        report = check_reseat(folder, d, nodes, tcp, u, v)
    else:
        report = original.verify_setup(folder, d, nodes, tcp, u, v)
    return dict(report, deep_observations=observations, reseated=reseat)


def check_fourth(points, v, limit, item):
    first, before, after, final = points
    motion = after-before
    displacement = after-first
    forecast = 6*after-5*before-first
    magnitude = float(np.linalg.norm(forecast)*1000)
    trigger = bool(magnitude < .05 and forecast@displacement < 0
                   and np.linalg.norm(displacement) < np.linalg.norm(before-first)
                   and np.linalg.norm(motion)*1000 >= .005)
    require(item.get('lead', False) is trigger, 'wrong lead decision')
    if not trigger:
        return parent.check_fourth(points, v, limit, item)
    require(limit == 2 and item['refreshed'] and 'returning' not in item
            and abs(magnitude-item['forecast_mm']) < 1e-8 and np.linalg.norm(displacement) < .00005,
            'invalid fourth lead trigger')
    start = first-.002*v
    target = first+.0000125*motion/np.linalg.norm(motion)
    if np.linalg.norm(target-start) > .002:
        target = start+.002*(target-start)/np.linalg.norm(target-start)
    tip = np.asarray(item['tip_m'])
    require(np.allclose(target, item['target_m'], atol=1e-11, rtol=0) and tip.shape == (3,)
            and np.linalg.norm(target-start) <= .002+1e-12 and (target-start)@v > 0
            and np.linalg.norm(target-first) <= .0000125+1e-12 and np.linalg.norm(target-after) < .00005,
            'lead or stroke budget')
    errors = [float(np.linalg.norm(final-x)*1000) for x in (first, target, tip)]
    keys = ('original_drift_mm', 'residual_mm', 'tip_error_mm')
    require(max(errors[1:]) < .05 and np.linalg.norm(tip-target) < .00005
            and all(abs(item[k]-value) < 1e-8 for k, value in zip(keys, errors)), 'lead closure errors')
    return target


def check_aim(d, nodes, v):
    records = d['multipoint']['aims']
    require(len(records) == len(d['tissue']['cut_events']) == 4 and all('lead' not in x for x in records[:3]),
            'wrong approach count or timing')
    frames = [f['phase'] for f in d['tracking']]
    active = [i for i, f in enumerate(d['monitor']) if f['stage'] == 'active']
    require(len(active) == len(frames), 'missing active samples')
    fk = run.base.CutterFK(**{k: np.asarray(x) if isinstance(x, list) else x
                             for k, x in read(run.base.FK)['calibration'].items()})
    for j, row in enumerate((3, 5, 7, 9)):
        a, b, c = (active[frames.index(phase+'_'+str(row))]-1 for phase in ('align', 'advance', 'cut'))
        item = records[j]
        require(b-a == (33 if j == 0 else 18) and c-b == 15
                and (item['row'], item['opening_frame'], item['closure_frame']) == (row, b, c)
                and (row == 9 or 'returning' not in item), 'endpoint timing')
        sample = nodes[[a, b-3, b, c]]
        points = (sample[:, row-1, 11]+sample[:, row, 12])/2-.0001*v
        limit = d['protocol']['max_advance_mm'][j]
        target = (check_fourth if row == 9 else mp.check_endpoint)(points, v, limit, item)
        begin, end = d['moves'][1+4*j:3+4*j]
        start, tip = (fk.pose(m['q'])[:, 3] for m in (begin, end))
        require(begin['closed'] and not end['closed'] and np.linalg.norm(start-(points[0]-.001*limit*v)) <= 1e-6
                and np.linalg.norm(tip-target) <= 1e-6 and np.linalg.norm(tip-item['tip_m']) <= 1e-5, 'cutter FK')
    return records


def score(folder, batch, pin, reference, archive):
    d = initial.registration(folder, batch, pin)
    check_offset(d)
    name = folder.name
    prev = reference.get(name)
    group = ('control' if name in batch['prior']['study']['controls'] else 'holdout' if not prev
             else 'history' if prev['group'] in ('holdout', 'history') else 'development')
    nodes, tcp, u, v = initial.entry(folder, d)
    prefix = old.prefix(folder, d, nodes, tcp)
    if prev and prev['placement_mm'] == d['placement']['offset_mm'] and 'reseat' not in d['setup']:
        require(prefix == prev['prefix'], 'different preparation with unchanged inputs')
    grip = d['grip']
    r = dict(name=name, group=group, fault=d['slot']['fault'], layer_mm=1000*grip['layer_m'],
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
    r['setup'] = setup_replay(folder, d, nodes, tcp, u, v, prev, archive)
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
    if d['phase'] != 'complete':
        parent.check_stop(folder, current, nodes, tcp, u, v, centre, rest, samples, r)
        return r
    require(d['passed'] == bool(not challenge or challenge['detected'] and r['signal_hit']), 'primary score mismatch')
    if not d['passed']:
        require(d['error'] == ('incorrect alarm or incomplete recovery' if r['signal_hit']
                             else 'missed expected signal'), 'unexplained rejection')
    r['history'] = prior.replay(current, nodes, tcp, u, v, centre)
    r['mechanics'] = prior.damage(folder, current)
    r['aim'] = check_aim(d, nodes, v)
    if name == 'test_c_minus':
        opening = r['aim'][-1]['opening_frame']
        r['matched_opening_frames'] = parent.compare_opening(folder, prev, archive, nodes, tcp, opening)
    r['feedback'] = audit.feedback(current, centre, rest, u, samples)
    post = (not challenge or r['signal_hit']) and all(hold[a]['min_deep'] >= 2 for a in ARMS)
    r.update(released=True, continuous_pass=post, both_pass=post and r['pre_pass'])
    return r


def summarize(rows, batch):
    require(len(rows) == len(batch['cases']) == 32 and {r['name'] for r in rows} == set(batch['cases']),
            'incomplete registration')
    groups = {g: [r for r in rows if r['group'] == g] for g in ('control', 'development', 'history', 'holdout')}
    require([len(rows) for rows in groups.values()] == [4, 16, 8, 4], 'incorrect group sizes')
    controls = sum(r['completed'] and r['replicated'] and r['released'] for r in groups.pop('control'))
    pairs = {}
    for name, cases in groups.items():
        for r in cases:
            key, sign = r['name'].rsplit('_', 1)
            pair = pairs.setdefault(key, {})
            require(sign in ('plus', 'minus') and sign not in pair, 'incorrect paired slot')
            pair[sign] = r
    require(len(pairs) == 14 and all(len(pair) == 2 for pair in pairs.values()), 'missing pair')
    for pair in pairs.values():
        a, b = pair['plus'], pair['minus']
        require(a['offset_v_mm'] == -b['offset_v_mm'] > 0 and all(a[k] == b[k] for k in
                ('group', 'layer_mm', 'depth_mm', 'friction', 'placement_mm', 'prefix', 'setup')),
                'different preparation within pair')
    counts, lost = {}, []
    for group, cases in groups.items():
        tally = parent.tally(cases)
        tally.update(reseated=sum(r['setup']['reseated'] for r in cases),
                     leads=sum(any(x.get('lead') for x in r.get('aim', [])) for r in cases))
        if group != 'holdout':
            tally['previous_both'] = sum(r['previous_both'] for r in cases)
            lost.extend(r['name'] for r in cases if r['previous_released'] and not r['released'])
        counts[group] = tally
    require(counts['development']['previous_both'] == 15 and counts['history']['previous_both'] == 5,
            'wrong reference')
    targets = {g: controls == 4 and values['both_pass'] == values['scheduled'] for g, values in counts.items()}
    return dict(controls_reproduced=controls, matched_pairs=len(pairs), lost_releases=lost,
                targets=targets, **counts)


def verify(root, archive):
    batch = run.manifest()
    _, pin = initial.sources(root, batch)
    before = read(run.REFERENCE)
    require(before['verifier_sha256'] == sha(Path(parent.__file__))
            and before['pilot_verifier_sha256'] == sha(Path(initial.__file__)), 'parent audit changed')
    reference = {r['name']: r for r in before['cases']}
    rows = [score(root/name, batch, pin, reference, archive) for name in batch['cases']]
    return dict(id=batch['reseat']['id'], batch_sha256=pin, parent_sha256=sha(run.REFERENCE),
                verifier_sha256=sha(Path(__file__)), evidence_verified=True, **summarize(rows, batch), cases=rows)


def flat_row(r):
    row = parent.flat_row(r)
    setup = r['setup']
    before, after = setup['deep_observations'][0], setup['deep_observations'][-1]
    row.update(reseated=setup['reseated'], correction_mm=setup.get('travel_mm'),
               entry_psm1_deep=len(before['ids']['psm1']), candidate_psm1_deep=len(after['ids']['psm1']),
               effective_depth_mm=setup['settings']['psm1']['depth_mm'],
               effective_shift_mm=setup['settings']['psm1']['shift_mm'],
               fourth_lead=any(item.get('lead') for item in r.get('aim', [])))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.archive)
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
    print({k: v for k, v in report.items() if k != 'cases'})
