"""Phase 2.9 physical replay. Score all pilot, development and holdout slots separately."""
import argparse
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np

import verify_bilateral_multipoint_v1 as mp
from verify_bilateral_multipoint_v1 import ARMS, START, grid, old, original, prior, read, require, sha, stops
import run_bilateral_continuous_v1 as run


def registration(folder, batch, pin):
    name = folder.name
    slot = batch['cases'][name]
    grip, recovery = old.expected_settings(name, slot)
    scale = np.clip(6.-10000*grip['layer_m'], 0., 1.)
    grip['arms']['psm3']['shift_mm'] = round(3.25+float(scale)*batch['offsets'][name], 9)
    initial, d = (read(folder/file) for file in ('protocol.json', 'result.json'))
    expected = dict(scenario=name, slot=slot, batch_sha256=pin, grip=grip, recovery=recovery,
                    mode='feedback', pull_m=.0002, adaptation=batch['prior']['adaptation'],
                    hashes=batch['prior']['parent']['parent']['previous']['sources'],
                    protocol=read(run.live.cut.SPEC), control=read(run.live.tension.SPEC), support_step_mm=.005)
    require(all(initial[k] == d[k] == value for k, value in expected.items()), 'unregistered input in '+name)
    require(initial['phase'] == 'start' and not initial['passed'] and initial['outcome'] == 'pending'
            and initial['setup'] == dict(steps=[], probes=[], actions=[])
            and not any(initial[k] for k in ('monitor', 'tracking', 'events', 'moves', 'decisions', 'checkpoints')),
            'nonempty initial evidence')
    require(d['outcome'] in ('completed', 'rejected') and d['passed'] == (d['outcome'] == 'completed')
            and d['passed'] == (d['phase'] == 'complete' and 'error' not in d), 'unscorable outcome')
    require(d['dedicated']['exited'] and d['dedicated']['ports_free'] and prior.guards(d['rcm'])
            and not d['tissue']['torn']
            and d['controller_sha256'] == read(prior.PARENT)['feedback']['mechanics']['controller_sha256'],
            'cleanup, motion guard, damage or physics mismatch')
    for kind, needed in [('support', d['monitor']), ('centre', d['tracking']), ('setup', d['setup']['steps'])]:
        path = folder/(kind+'.npz')
        require(path.exists() == bool(needed) == (kind+'_sha256' in d), 'missing or unexpected '+kind)
        if needed:
            require(sha(path) == d[kind+'_sha256'], 'changed '+kind)
    return d


def deep_samples(d, nodes, tcp, u, v):
    """Recover depths and half-layer margins directly from positions and verified face heights."""
    half = d['grip']['layer_m']/2
    result = []
    for k, f in enumerate(d['monitor']):
        row = {}
        for j, (arm, sign) in enumerate(ARMS.items()):
            cs = f['contacts'][arm]
            ids = [c['node'] for c in cs]
            points = nodes[k].reshape(-1, 3)[ids]
            edge = nodes[k, :, 0 if sign == 1 else -1]
            depths = prior.parent.audit.edge_depths(edge, points, sign*u, v)
            pose = tcp[k, j]
            ys = (points-pose[:, 3])@pose[:, 1]
            values = []
            for i, depth, y, c in zip(ids, depths, ys, cs):
                if depth >= 2.5:
                    margin = 1000*min(half-(c['upper']-y), half-(y-c['lower']))
                    require(margin > 0, 'deep point without squeeze')
                    values.append((i, float(margin)))
            row[arm] = sorted(values)
        result.append(row)
    return result


def second_margin(samples, arm):
    margins = []
    for row in samples:
        strengths = sorted(x for _, x in row[arm])
        margins.append(strengths[-2] if len(strengths) >= 2 else 0.)
    return min(margins)


def rate(d, record, support, resumed, pull, strain):
    cfg = d['control']
    for arm in ARMS:
        values = record['deep'][arm]
        require([v['node'] for v in values] == [i for i, _ in support[arm]]
                and all(abs(item['margin_mm']-m) < 1e-8 for item, (_, m) in zip(values, support[arm])),
                'wrong support observation')
    counts = sorted(len(support[a]) for a in ARMS)
    limited = resumed and strain-cfg['target'] > cfg['deadband'] and (counts[0] < 2 or counts == [2, 2])
    limit = .005 if limited else .025
    expected = prior.tension.decision(dict(cfg, max_step_mm=limit), 'feedback', pull, strain)
    require(record['step_limit_mm'] == limit and all(record[k] == val for k, val in expected.items()),
            'support or pull decision mismatch')
    return expected['after_mm'], limited


def feedback(d, centre, rest, u, samples):
    frames = d['tracking']
    closures = [f['closures'] for f in frames]
    require(closures == [0]*176+[1]*71+[2]*71+[3]*71+[4]*53, 'closure schedule')
    cfg = d['control']
    moving, fixed = prior.tension.recompute(centre, rest, np.array(closures), cfg['sentinel_row'])
    for key, values in [('strain', moving), ('fixed_strain', fixed)]:
        require(np.allclose(values, [f[key] for f in frames], atol=1e-10, rtol=0), 'strain replay')
    schedule = [(start+t, t, c) for c, start in enumerate((184, 255, 326, 397), 1)
                for t in cfg['review_ticks']]
    require(len(d['decisions']) == len(schedule) == 20, 'feedback count')
    pull, cursor = .2, 0
    origins = d['origins'].copy()
    active = [i for i, f in enumerate(d['monitor']) if f['stage'] == 'active']
    event = d['events'][0] if d['events'] else None
    limited = []
    for step, frame in enumerate(frames, 1):
        require(frame['pull_mm'] == pull and (.02 if frame['closures'] else .04) <= frame['strain'] <= .25,
                'pull or strain band')
        if event and step == START+1:
            origins[event['arm']] = event['origin']
        if cursor == 20 or step != schedule[cursor][0]:
            continue
        item = d['decisions'][cursor]
        require((item['step'], item['tick'], item['closures']) == schedule[cursor]
                and frame['phase'] == 'review_'+str(prior.tension.TARGETS[item['closures']-1])
                and frame['tick'] == item['tick'], 'misplaced feedback')
        k = active[step-1]
        pull, capped = rate(d, item, samples[k], bool(event and k > event['end']), pull, frame['strain'])
        prior.tension.check_motion(item, origins, u)
        if capped:
            limited.append(step)
        cursor += 1
    require(cursor == 20, 'missing feedback')
    endpoints = moving[[355, 426]]
    return dict(limited=limited, final_pull_mm=pull, review_strains=endpoints.tolist(),
                late_mae=float(np.mean(abs(endpoints-cfg['target']))))


def check_reentry(folder, d, nodes, u, v, trace, spec):
    info, grip = d['multipoint'], d['effective_grip']
    if not d['events'] or d['events'][0]['arm'] != 'psm1':
        return mp.regrasp(folder, d, spec, nodes, u, v, trace)
    k = d['events'][0]['start']+16
    require(d['monitor'][k]['stage'] == 'withdraw' and not d['monitor'][k]['contacts']['psm1'],
            'planning before withdrawal')
    plan = mp.reentry_plan(folder/'psm1_closed.npz', nodes[k], u, v, grip, spec)
    plan['previous_mm'] = plan['selected_mm']
    if len(plan['alternative_ids']) >= 2 and len(plan['current_ids']) <= len(plan['alternative_ids']):
        plan['selected_mm'] = plan['alternative_mm']
    require(info['plan'] == plan, 'incorrect re-entry geometry')
    effective = deepcopy(grip)
    effective['arms']['psm1']['depth_mm'] = plan['selected_mm']
    require(effective == d['regrasp_grip'], 'unscheduled grip change')
    checks = [dict(frame=trace[name]['frame'], stage=stage, ids=sorted(trace[name]['deep']))
              for name, stage in (('reclosed', 'reclosed'), ('first_reload','first_reload'), ('settled','recovered'))]
    require(checks == info['checks'] and all(len(c['ids']) >= 2 for c in checks), 'deep support gate')
    return effective


def score(folder, batch, pin, reference):
    d = registration(folder, batch, pin)
    name, grip = folder.name, d['grip']
    control = name in batch['prior']['study']['controls']
    stage = batch['stage']
    group = ('control' if control else 'pilot' if stage == 'pilot' else
             'development' if name in reference else 'holdout')
    parent = reference.get(batch['study']['pilot_source'] if group == 'pilot' else name)
    with np.load(folder/'support.npz', allow_pickle=False) as z:
        nodes, tcp, u, v = z['nodes'], z['tcp'], z['u'], z['v']
    require(len(nodes) == len(tcp) == len(d['monitor']), 'unrecorded motion')
    nominal = folder.parent/'nominal'
    shift = grip['arms']['psm3']['shift_mm']-3.25
    with np.load(folder/'psm3_entry.npz', allow_pickle=False) as f, np.load(
            nominal/'psm3_entry.npz', allow_pickle=False) as ref:
        diff = f['tcp'][:, 3]-ref['tcp'][:, 3]
        require(np.linalg.norm(diff*1000-shift*v) < .01 and np.array_equal(u, f['u'])
                and np.array_equal(v, f['v']), 'PSM3 entry mismatch')
    prefix = old.prefix(folder, d, nodes, tcp)
    if parent and abs(shift) < 1e-10:
        require(prefix == parent['prefix'], 'unchanged input has different preparation')
    result = dict(name=name, group=group, fault=d['slot']['fault'], layer_mm=grip['layer_m']*1000,
                  friction=grip['friction'], depth_mm=grip['arms']['psm1']['depth_mm'],
                  offset_v_mm=d['slot'].get('offset_v_mm'), psm3_shift_mm=grip['arms']['psm3']['shift_mm'],
                  outcome=d['outcome'], rejection=d.get('error'), phase=d['phase'], completed=d['passed'],
                  prefix=prefix, support_sha256=d['support_sha256'], protocol_sha256=sha(folder/'protocol.json'),
                  result_sha256=sha(folder/'result.json'), centre_sha256=d['centre_sha256'],
                  replicated=bool(parent and d['support_sha256'] == parent['support_sha256']),
                  previous_continuous=all(parent['hold'][a]['min_deep'] >= 2 for a in ARMS) if parent else None,
                  previous_released=parent['released'] if parent else None,
                  closures=len(d['tissue']['cut_events']), initial_grip=False, released=False,
                  physical_recovery=None, primary=None, signal_hit=False, multi_pass=False,
                  continuous_pass=False, psm3_second_margin_mm=None)
    result['setup'] = original.verify_setup(folder, d, nodes, tcp, u, v)
    initial = dict(d, grip=d['effective_grip'])
    loaded, result['initial'] = grid.initial_support(folder, initial)
    if not loaded:
        old.preload_stop(folder, initial, result, nodes, tcp, u, v)
        return result
    require(result['setup']['accepted'] and np.allclose(u, d['inward'], rtol=0, atol=1e-12)
            and prefix['steps'] == START, 'unverified setup')
    result['initial_grip'] = True
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    trace = old.depth_trace(d, nodes, u, v)
    signals = mp.alarm_flags(d)
    active_grip = check_reentry(folder, d, nodes, u, v, trace, batch['prior']['extension'])
    current = dict(d, grip=active_grip)
    challenge = grid.check_challenge(current, nodes, tcp, v)
    if d['slot']['fault'] == 'nominal':
        require(not signals and not d['events'] and not challenge and d['passed'], 'false alarm')
    else:
        require(challenge and len(signals) == 1 and signals[0]['frame'] == START
                and signals[0]['arm'] == challenge['arm'], 'incorrect first alarm')
        expected = d['recovery']['scenarios'][name]['expected']
        signal = signals[0]['signals'][expected]
        restored = stops.physical_pause(folder, current, challenge, nodes, tcp, rest, u, v)
        require(restored, 'unverified regrasp')
        result.update(physical_recovery=restored, primary=challenge['alarm'], signal_hit=signal)
        if challenge['detected']:
            require(grid.recovery(folder, current, challenge, nodes, tcp, rest, u, v) == restored,
                    'recovery mismatch')
    require(d['phase'] == 'complete', 'unverified stop in '+name)
    require(d['passed'] == bool(not challenge or (challenge['detected'] and result['signal_hit'])),
            'primary score mismatch')
    if not d['passed']:
        require(d['error'] == ('incorrect alarm or incomplete recovery' if result['signal_hit']
                               else 'missed expected signal'), 'unexplained rejection')
    result['history'] = prior.replay(current, nodes, tcp, u, v, centre)
    result['mechanics'] = prior.damage(folder, current)
    result['aim'] = mp.check_aim(d, nodes, v)
    samples = deep_samples(d, nodes, tcp, u, v)
    result['feedback'] = feedback(current, centre, rest, u, samples)
    hold = mp.hold_window(folder, d, nodes, tcp, u, v)
    start = hold['start_frame']
    for arm in ARMS:
        require(hold[arm]['min_deep'] == min(len(row[arm]) for row in samples[start:]), 'deep count mismatch')
    before = samples[:START]
    qualified = bool(not challenge or (result['physical_recovery'] and result['signal_hit']))
    result.update(released=True, multi_pass=qualified, hold=hold,
                  pre_below_two={a:sum(len(row[a]) < 2 for row in before) for a in ARMS},
                  psm3_second_margin_mm=second_margin(samples[start:], 'psm3'),
                  psm1_second_margin_mm=second_margin(samples[start:], 'psm1'),
                  plan=d['multipoint'].get('plan'), contact_depths=trace, alarms=signals,
                  continuous_pass=qualified and all(hold[a]['min_deep'] >= 2 for a in ARMS))
    return result


def tally(rows):
    for r in rows:
        require(not r['completed'] or (r['multi_pass'] and r['primary'] == 'slip'), 'primary overclaim')
        require(r['multi_pass'] == bool(r['initial_grip'] and r['signal_hit'] and r['physical_recovery']
                                        and r['released']), 'unsupported completion')
        require(r['continuous_pass'] == bool(r['multi_pass'] and all(r['hold'][a]['min_deep'] >= 2
                                                                   for a in ARMS)), 'intermittent support')
    counts = {key:sum(bool(r[key]) for r in rows) for key in
              ('initial_grip', 'physical_recovery', 'signal_hit', 'released', 'completed',
               'multi_pass', 'continuous_pass')}
    counts.update(scheduled=len(rows), closures=sum(r['closures'] for r in rows))
    counts['two_deep'] = {a:sum(r['released'] and r['hold'][a]['min_deep'] >= 2 for r in rows) for a in ARMS}
    return counts


def summarize(rows, batch):
    require(len(rows) == len(batch['cases']) and {r['name'] for r in rows} == set(batch['cases']),
            'incomplete schedule')
    controls = [r for r in rows if r['group'] == 'control']
    copies = sum(r['completed'] and r['replicated'] and r['released'] for r in controls)
    if batch['stage'] == 'pilot':
        trials = [r for r in rows if r['group'] == 'pilot']
        require(len(controls) == 1 and len(trials) == 3, 'pilot denominator')
        selected = run.select(rows, batch['offsets']) if copies else None
        return dict(control_match=copies == 1, selected_mm=selected, pilot=tally(trials))
    dev = [r for r in rows if r['group'] == 'development']
    fresh = [r for r in rows if r['group'] == 'holdout']
    require(len(controls) == 4 and len(dev) == 16 and len(fresh) == 4, 'wrong denominators')
    pairs = {}
    for r in dev+fresh:
        key, direction = r['name'].rsplit('_', 1)
        group = pairs.setdefault(key, {})
        require(direction in ('plus', 'minus') and direction not in group, 'invalid pair')
        group[direction] = r
    for pair in pairs.values():
        a, b = pair['plus'], pair['minus']
        require(a['prefix'] == b['prefix'] and a['offset_v_mm'] == -b['offset_v_mm'] > 0,
                'mismatched direction or prefix')
    require(len(pairs) == 10 and sum(r['previous_continuous'] for r in dev) == 6, 'wrong baseline')
    development, holdout = tally(dev), tally(fresh)
    retained = all(not r['previous_released'] or r['released'] for r in dev)
    return dict(controls_reproduced=copies, matched_pairs=len(pairs), development=development,
                holdout=holdout, previous_continuous=6, releases_retained=retained,
                progress=copies == 4 and retained and development['continuous_pass'] >= 7,
                development_target_met=copies == 4 and development['continuous_pass'] == 16,
                holdout_target_met=holdout['continuous_pass'] == 4)


def verify(root, pilot=None):
    batch = read(root/'registration.json')
    require(batch == run.manifest(pilot), 'unregistered trial or source drift')
    grid.check_sources(batch['prior']['parent']['parent']['previous'])
    ref = read(run.PARENT)
    require(ref['verifier_sha256'] == sha(Path(mp.__file__)), 'parent verifier drift')
    baseline = read(mp.run.PARENT)
    require(baseline['verifier_sha256'] == sha(Path(old.__file__))
            and baseline['stop_verifier_sha256'] == sha(Path(stops.__file__)), 'earlier verifier drift')
    prior_rows = {c['name']:c for c in ref['cases']}
    outcomes = read(root/'outcomes.json')
    require(set(outcomes) == set(batch['cases']) == {p.name for p in root.iterdir() if p.is_dir()}
            and all(read(root/n/'result.json')['outcome'] == outcomes[n] for n in outcomes), 'incomplete grid')
    pin = sha(root/'registration.json')
    rows = [score(root/n, batch, pin, prior_rows) for n in batch['cases']]
    summary = summarize(rows, batch)
    return dict(id=batch['study']['id'], stage=batch['stage'], batch_sha256=pin,
                parent_sha256=sha(run.PARENT), pilot_sha256=batch.get('pilot_sha256'),
                verifier_sha256=sha(Path(__file__)), evidence_verified=True, **summary, cases=rows)


def flat_row(r):
    row = {key:r[key] for key in ('name', 'group', 'layer_mm', 'friction', 'depth_mm', 'offset_v_mm',
                                  'psm3_shift_mm', 'primary', 'initial_grip', 'signal_hit', 'released', 'completed',
                                  'multi_pass', 'previous_continuous', 'continuous_pass', 'replicated', 'rejection')}
    row['reentry_mm'] = (r.get('plan') or {}).get('selected_mm')
    row['hold_frames'] = r.get('hold', {}).get('frames')
    for a in ARMS:
        h = r.get('hold', {}).get(a, {})
        row[a+'_pre_below_two'] = r.get('pre_below_two', {}).get(a)
        row[a+'_transport_mm'] = r['initial'].get(a, {}).get('transport_mm')
        for key in ('min_contacts', 'min_deep', 'min_deepest_mm', 'below_two_steps',
                    'longest_below_two_steps', 'first_below_two_phase'):
            row[a+'_'+key] = h.get(key)
        row[a+'_second_margin_mm'] = r.get(a+'_second_margin_mm')
    row['limited_steps'] = len(r['feedback']['limited']) if 'feedback' in r else None
    row['late_mae'] = r.get('feedback', {}).get('late_mae')
    row['max_tip_error_mm'] = max((e['tip_error_mm'] for e in r.get('aim', [])), default=None)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.pilot)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run.base.write(args.out, report)
    if args.csv:
        entries = [flat_row(r) for r in report['cases']]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(entries[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
    print({k:v for k, v in report.items() if k != 'cases'})
