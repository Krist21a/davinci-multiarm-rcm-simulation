"""Replay the mechanical robustness grid, including partial runs and their denominators."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import verify_bilateral_regrasp_v1 as prior
from verify_bilateral_regrasp_v1 import ARMS, parent, read, require, sha
import run_bilateral_robustness_v1 as runner

REFERENCE = {'nominal': 'nominal', 'slip_plus': 'slip', 'drop_2': 'drop'}


def check_sources(batch):
    require(batch == runner.manifest(), 'registered grid or sources changed')
    require(sha(Path(prior.__file__)) == read(runner.PARENT)['verifier_sha256'], 'prior verifier drift')
    roots = ('config/task', 'src/tissue', 'scripts/task', 'scripts/analysis', 'scenes', 'scripts/build')
    reports = {'summary.json': runner.live.tension.PARENT, 'score.json': runner.live.PARENT}
    for name, expected in batch['sources'].items():
        paths = [reports[name]] if name in reports else [runner.ROOT/root/name for root in roots]
        require(any(p.is_file() and sha(p) == expected for p in paths), 'parent source drift: '+name)


def verify_registration(folder, name, spec, batch_sha):
    initial, data = (read(folder/path) for path in ('protocol.json', 'result.json'))
    grip, recovery = runner.settings(spec, name)
    expected = dict(scenario=name, slot=spec['cases'][name], batch_sha256=batch_sha,
                    grip=grip, recovery=recovery, mode='feedback', pull_m=.0002,
                    hashes=read(runner.PARENT)['sources'],
                    protocol=read(runner.live.cut.SPEC), control=read(runner.live.tension.SPEC))
    require(all(data[k] == initial[k] == val for k, val in expected.items()), 'registration drift: '+name)
    require(initial['outcome'] == 'pending' and not initial['passed'] and not initial['monitor']
            and not initial['events'] and not initial['decisions'], 'invalid initial evidence')
    require(data['outcome'] in ('completed', 'rejected') and data['passed'] == (data['outcome'] == 'completed'),
            'incomplete trial: '+name)
    require(data['dedicated']['exited'] and data['dedicated']['ports_free']
            and data['controller_sha256'] == read(prior.PARENT)['feedback']['mechanics']['controller_sha256'],
            'simulator cleanup or staged physics')
    for key, records in [('support', 'monitor'), ('centre', 'tracking')]:
        if data[records]:
            require(sha(folder/(key+'.npz')) == data[key+'_sha256'], 'changed '+key+' evidence')
    return data


def snapshot(folder, data, phase, arm):
    """Independently measure edge depth, even when the requested bite failed."""
    c = data['checkpoints'][phase]['contacts'][arm]
    ids = [x['node'] for x in c]
    with np.load(folder/f'{arm}_{phase}.npz', allow_pickle=False) as s:
        nodes, tcp, u, v = s['nodes'], s['tcp'], s['u'], s['v']
        meshes = [(s[k], s[k+'_faces']) for k in runner.live.grip.FACES]
        if ids:
            parent.audit.verify(nodes, tcp, *meshes, c, data['grip']['layer_m'], 1)
    side = ARMS[arm]*u
    edge = nodes.reshape(14, 24, 3)[:, 0 if ARMS[arm] == 1 else -1]
    depth = parent.audit.edge_depths(edge, np.vstack([tcp[:, 3], nodes[ids]]), side, v)
    return dict(count=len(ids), tcp_depth_mm=float(depth[0]),
                deepest_mm=float(depth[1:].max()) if ids else None), nodes, side


def initial_support(folder, data):
    stages = data['checkpoints']
    result = {}
    for arm in ARMS:
        if not (folder/f'{arm}_closed.npz').exists():
            continue
        result[arm], before, side = snapshot(folder, data, 'closed', arm)
        if 'preload_ids' in data:
            info, loaded, _ = snapshot(folder, data, 'loaded', arm)
            ids = data['preload_ids'][arm]
            require(len(data['tracking']) >= 128 and len(ids) >= 3, 'incomplete preload')
            persistent = {c['node'] for c in stages['closed']['contacts'][arm]}
            for frame in data['tracking'][:128]:
                persistent.intersection_update(frame[arm]['ids'])
                require(frame['phase'] == 'preload' and frame['closures'] == 0 and .04 <= frame['strain'] <= .25
                        and frame[arm]['deepest_mm'] >= 2.5, 'invalid preload')
            require(sorted(persistent) == ids and info['deepest_mm'] >= 2.5, 'invalid loaded support')
            mm = float(np.median((loaded[ids]-before[ids])@(-side))*1000)
            if arm in data['transport_mm']:
                require(abs(data['transport_mm'][arm]-mm) < 1e-9, 'inconsistent preload transport')
            result[arm].update(transport_mm=mm, persistent=len(ids))
    passed = 'origins' in data
    if passed:
        require(set(result) == set(ARMS) and all(i['deepest_mm'] >= 2.5 and i['transport_mm'] >= .16
                and i['count'] >= 3 for i in result.values()), 'unsupported preload claim')
    return passed, result


def check_challenge(data, nodes, tcp, v):
    """Identify the command from readback, not just the scenario name."""
    cfg = data['recovery']
    fault = cfg['scenarios'][data['scenario']]
    start = cfg['injection_after_step']
    if not fault or len(nodes) <= start:
        return None
    expected = data['slot'].get('review', 2)
    arm = fault['arm']
    idx = list(ARMS).index(arm)
    frame = data['monitor'][start]
    prior_frame = data['tracking'][start-1]
    require(frame['step_before'] == start and frame['closures'] == expected and prior_frame['tick'] == 30
            and prior_frame['phase'] == 'review_'+str(prior.tension.TARGETS[expected-1]), 'wrong timing')
    actual = tcp[start, idx, :, 3]-tcp[start-1, idx, :, 3]
    require(np.linalg.norm(actual-.001*fault.get('offset_v_mm', 0.)*v) < 1e-5, 'incorrect perturbation')
    h = frame['health'][arm]
    if 'open_rad' in fault:
        require(not frame['contacts'][arm] and np.allclose(frame['jaw_rad'][arm], fault['open_rad'],
                atol=1e-6, rtol=0), 'missing aperture disturbance')
    return dict(arm=arm, review=expected, start=start, alarm=h['state'], drift_mm=h['drift_mm'],
                contacts=len(frame['contacts'][arm]), detected=frame['stage'] == 'alarm' and
                h['state'] == fault['expected'] and bool(data['events']) and data['events'][0]['arm'] == arm)


def recovery(folder, data, challenge, nodes, tcp, rest, u, v):
    """Check reclosure at different reviews, including the moving strain window."""
    if not challenge or not data['events'] or not data['events'][0]['resumed']:
        return None
    e = data['events'][0]
    a = challenge['arm']
    j = list(ARMS).index(a)
    other = list(ARMS)[1-j]
    start, closed, end = e['start'], e['reclosed'], e['end']
    review = challenge['review']
    rows = prior.tension.TARGETS[review-1]
    frames = data['monitor']
    require(challenge['detected'] and start == challenge['start'] and closed-start == 34
            and len(data['events']) == 1 and e['alarm'] == frames[start]['health'][a], 'wrong recovery')
    pull = data['tracking'][start-1]['pull_mm']
    require(pull == e['pull_mm'] and pull > 0., 'no traction test')
    count = int(np.ceil(pull/data['control']['max_step_mm']))
    settle = data['recovery']['stable_steps']
    stages = ['alarm']+['open']*2+['withdraw']*14+['locate']*2+['enter']*8+['close']*8
    stages += ['reload']*(2*count)+['settle']*settle
    require([f['stage'] for f in frames[start:end+1]] == stages, 'recovery chronology')
    cfg = data['grip']['arms'][a]
    side = ARMS[a]*u
    edge = nodes[start+16, 6:8, 0 if ARMS[a] == 1 else -1].mean(0)
    origin = edge+.001*(cfg['shift_mm']*v-.05*np.cross(u, v)+cfg['depth_mm']*side)
    require(np.linalg.norm(origin-e['origin']) < 1e-8, 'stale regrasp origin')
    angles = [data['recovery']['scenarios'][data['scenario']].get('open_rad', cfg['close_rad'])]
    angles += [data['grip']['open_rad']]*26 + list(np.repeat([.035, .020, .016, cfg['close_rad']], 2))
    angles += [cfg['close_rad']]*(end-closed)
    for k in range(start, end+1):
        frame = frames[k]
        require(frame['closures'] == frame['blade_events'] == review and frame['closed'] and frame['unchanged']
                and not frame['torn'] and prior.guards(frame['rcm'])
                and np.allclose(frame['cutter_q'], data['moves'][0]['q'], atol=1e-6, rtol=0), 'unsafe pause')
        require(np.allclose(tcp[k, 1-j], tcp[start-1, 1-j], atol=1e-6, rtol=0), 'other arm moved')
        for arm, angle in ((a, angles[k-start]), (other, data['grip']['arms'][other]['close_rad'])):
            require(len(frame['jaw_rad'][arm]) == 2 and np.allclose(frame['jaw_rad'][arm], angle,
                    atol=1e-6, rtol=0), 'aperture mismatch')
        if start < k <= start+26:
            require(not frame['contacts'][a], 'residual contact')
        if k >= closed:
            moved = pull*min(1, (k-closed+1)//2/count)
            require(np.linalg.norm(tcp[k, j, :, 3]-origin+.001*moved*side) < 1e-5, 'reload motion')
    band = slice(rows+2, 13)
    raw = nodes[start:end+1, band]
    strains = np.median(np.linalg.norm(raw[:, :, 12]-raw[:, :, 11], axis=-1)/rest[band]-1, axis=1)
    require(np.all((.02 <= strains) & (strains <= .25))
            and np.allclose(strains, [f['strain'] for f in frames[start:end+1]], atol=1e-10, rtol=0),
            'incorrect pause strain')
    for phase, k in (('reclosed', closed), ('recovered', end)):
        for i, arm in enumerate(ARMS):
            depth = prior.check_snapshot(folder, data, phase, arm, nodes[k], tcp[k, i], frames[k])
            if a == arm and phase == 'recovered':
                final_depth = depth
    ids = frames[end]['health'][a]['retained']
    shift = float(np.median((nodes[end]-nodes[closed]).reshape(-1, 3)[ids]@(-side))*1000)
    before = data['tracking'][start-1]['strain']
    require(len(ids) >= 3 and ids == e['retained'] and abs(shift-e['transport_mm']) < 1e-9 and shift >= .8*pull,
            'poor recovered transport')
    require(before == e['strain_before'] and abs(strains[-1]-e['strain_after']) < 1e-10
            and abs(before-strains[-1]) <= data['recovery']['strain_recovery_tolerance'], 'recovery strain')
    return dict(steps=end-start+1, retained=len(ids), deepest_mm=final_depth, pull_mm=pull,
                transport_mm=shift, strain_before=before, strain_after=float(strains[-1]))


def check_refusal(folder, data, support, nodes, tcp, u, v):
    """Only classify refusals that the recorded physical evidence explains."""
    error = data['error']
    if error == 'insufficient audited depth':
        require(data['phase'] == 'prepare' and any(h['deepest_mm'] < 2.5 for h in support.values()),
                'no shallow contact')
        return 'depth'
    if error.endswith(' excessive slip'):
        arm = error.split()[0]
        require(data['phase'] == 'preload' and support[arm]['transport_mm'] < .16, 'no transport deficit')
        return 'transport'
    if error == 'hold: cannot recover grip in this state':
        require(data['phase'] == 'preload' and not data['events'], 'unexpected stop location')
        last = data['monitor'][-1]
        require(last['stage'] == 'alarm' and len(nodes) == len(data['tracking'])+1, 'late stop')
        for j, (a, sign) in enumerate(ARMS.items()):
            ref = prior.monitor.reference(data['checkpoints']['closed']['contacts'][a])
            common = set(ref)
            for k, frame in enumerate(data['monitor']):
                health = prior.monitor.measure(nodes[k], tcp[k, j], frame['contacts'][a], ref, common,
                                               sign*u, v, 0 if sign == 1 else -1, data['grip']['layer_m'],
                                               3, 2.5, .15)
                require(health == frame['health'][a] and (frame is last or health['state'] == 'stable'),
                        'inconsistent preload alarm')
                common.intersection_update(health['retained'])
        require(any(h['state'] != 'stable' for h in last['health'].values()), 'no alarm')
        return 'support'
    raise ValueError('unexplained refusal in '+folder.name+': '+error)


def verify_case(folder, name, spec, batch_sha, reference=None):
    data = verify_registration(folder, name, spec, batch_sha)
    loaded, support = initial_support(folder, data)
    nodes = tcp = u = v = centre = rest = None
    if data['monitor']:
        with np.load(folder/'support.npz', allow_pickle=False) as s:
            nodes, tcp, u, v = s['nodes'], s['tcp'], s['u'], s['v']
        require(len(nodes) == len(tcp) == len(data['monitor']), 'missing monitor frames')
    if data['tracking']:
        with np.load(folder/'centre.npz', allow_pickle=False) as s:
            centre, rest = s['centre'], s['rest']
    if loaded:
        require(np.allclose(data['inward'], u, atol=1e-12, rtol=0), 'different sheet axes')
    fault = data['slot']['fault']
    challenge = check_challenge(data, nodes, tcp, v) if loaded else None
    restored = recovery(folder, data, challenge, nodes, tcp, rest, u, v)
    result = dict(name=name, fault=fault, initial_grip=loaded, initial=support,
                  depth_mm=data['grip']['arms']['psm1']['depth_mm'], layer_mm=data['grip']['layer_m']*1000,
                  friction=data['grip']['friction'], setting=data['slot'],
                  challenge=challenge, recovery=restored, completed=data['passed'],
                  monitored_steps=len(data['monitor']), closures=len(data['tissue']['cut_events']),
                  tears=data['tissue']['torn'], result_sha256=sha(folder/'result.json'),
                  protocol_sha256=sha(folder/'protocol.json'), support_sha256=data.get('support_sha256'))
    require(prior.guards(data['rcm']) and result['tears'] == 0, 'RCM or tear fault')
    if not data['passed']:
        result['rejection'] = check_refusal(folder, data, support, nodes, tcp, u, v)
        result['phase'] = data['phase']
        if data['monitor']:
            result['last_health'] = data['monitor'][-1]['health']
            start_time = data['checkpoints']['closed']['t']
            require(all(abs(f['time_s']-start_time-(k+1)*.05) < 1e-8 and not f['closures']
                        for k, f in enumerate(data['monitor'])), 'unobserved preload step')
        if result['rejection'] == 'transport':
            require(len(nodes) == len(data['tracking']) == 128, 'incomplete preload')
            for j, arm in enumerate(ARMS):
                prior.check_snapshot(folder, data, 'loaded', arm, nodes[-1], tcp[-1, j], data['monitor'][-1])
        require(not loaded and not data['moves'] and not data['events'] and not result['closures']
                and read(folder/'uncut.json') == read(folder/'final.json'), 'unexpected damage or motion')
        return result
    require(data['phase'] == 'complete' and 'error' not in data and loaded, 'incomplete task')
    require((fault == 'nominal' and not data['events']) or
            (fault != 'nominal' and challenge and challenge['detected'] and restored), 'challenge incomplete')
    result['mechanics'] = prior.damage(folder, data)
    prior.feedback(data, centre, rest, u)
    result['history'] = prior.replay(data, nodes, tcp, u, v, centre)
    if name in REFERENCE:
        baseline = read(runner.PARENT)['runs'][REFERENCE[name]]
        require(all(data[k] == baseline[k] for k in ('centre_sha256', 'support_sha256')),
                'different trajectory from prior run: '+name)
        result['replicated'] = REFERENCE[name]
    if name != 'nominal' and not {'depth_mm', 'layer_m', 'friction'}.intersection(data['slot']):
        stop = challenge['start']
        require(reference is not None and np.array_equal(nodes[:stop], reference['nodes'][:stop])
                and np.array_equal(tcp[:stop], reference['tcp'][:stop]), 'different pre-event trajectory')
        result['prefix_equal_steps'] = stop
    return result


def fraction(successes, total):
    require(0 <= successes <= total, 'incorrect denominator')
    return dict(successes=successes, total=total, fraction=successes/total if total else None)


def counts(results):
    planned = [r for r in results if r['fault'] != 'nominal']
    actual = [r for r in planned if r['challenge']]
    restored = sum(bool(r['recovery']) for r in actual)
    return dict(initial_grip=fraction(sum(r['initial_grip'] for r in results), len(results)),
                applied=fraction(len(actual), len(planned)),
                detected=fraction(sum(r['challenge']['detected'] for r in actual), len(actual)),
                recovered_per_applied=fraction(restored, len(actual)),
                recovered_per_scheduled=fraction(restored, len(planned)),
                completed=fraction(sum(r['completed'] for r in results), len(results)))


def flat_row(row):
    fields = {k: row[k] for k in ('name', 'depth_mm', 'layer_mm', 'friction', 'fault', 'initial_grip',
                                  'completed', 'closures', 'tears', 'monitored_steps')}
    fields['rejection'] = row.get('rejection')
    for arm, details in row['initial'].items():
        for key in ('count', 'tcp_depth_mm', 'deepest_mm', 'persistent', 'transport_mm'):
            fields[arm+'_'+key] = details.get(key)
    for group, keys in [('challenge', ('arm', 'review', 'alarm', 'drift_mm', 'contacts', 'detected')),
                        ('recovery', ('steps', 'pull_mm', 'transport_mm', 'deepest_mm', 'retained',
                                      'strain_before', 'strain_after'))]:
        for key in keys:
            fields[group+'_'+key] = (row[group] or {}).get(key)
    return fields


def verify(root):
    batch = read(root/'registration.json')
    check_sources(batch)
    spec = batch['screen']
    require(set(spec['cases']) == {p.name for p in root.iterdir() if p.is_dir()}, 'missing or extra slots')
    outcomes = read(root/'outcomes.json')
    require(outcomes.keys() == spec['cases'].keys(), 'incomplete collection')
    require(all(outcomes[n] == read(root/n/'result.json')['outcome'] for n in outcomes), 'status mismatch')
    with np.load(root/'nominal/support.npz', allow_pickle=False) as s:
        control = dict(nodes=s['nodes'], tcp=s['tcp'])
    pin = sha(root/'registration.json')
    rows = [verify_case(root/n, n, spec, pin, control) for n in spec['cases']]
    return dict(id=spec['id'], evidence_verified=True, all_completed=all(r['completed'] for r in rows),
                batch_sha256=pin, verifier_sha256=sha(Path(__file__)),
                prior_verifier_sha256=sha(Path(prior.__file__)), counts=counts(rows), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    summary = verify(args.root)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        rows = [flat_row(row) for row in summary['cases']]
        with args.csv.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps(summary['counts'], indent=2))
    for row in summary['cases']:
        print(row['name'], row.get('rejection', 'completed'))
