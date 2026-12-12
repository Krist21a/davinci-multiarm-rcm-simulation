"""Offline mechanical replay of the registered nominal, slip and loss trials."""
import argparse
import json
from pathlib import Path

import numpy as np

import verify_bilateral_tension_v1 as tension
from verify_bilateral_tension_v1 import ROOT, ARMS, parent, read, sha, require
import bilateral_grip_monitor as monitor

SPEC = ROOT/'config/task/bilateral_regrasp_v1.json'
PARENT = ROOT/'validation/task/bilateral_tension_v1/score.json'


def registration(folder, data, name):
    initial = read(folder/'protocol.json')
    outcome = (False, 'stopped') if name == 'open_drop' else (True, 'complete')
    require((data['passed'], data['phase']) == outcome and 'error' not in data and data['dedicated']['exited']
            and data['dedicated']['ports_free'], 'incomplete trial')
    require(data['mode'] == 'feedback' and data['scenario'] == name and data['pull_m'] == .0002,
            'wrong run')
    for key in ('mode', 'scenario', 'hashes', 'grip', 'protocol', 'recovery', 'control', 'pull_m'):
        require(initial[key] == data[key], 'registration mismatch: '+key)
    old = read(PARENT)['feedback']['mechanics']
    hashes = dict(old['sources'])
    for path in (SPEC, PARENT, ROOT/'scripts/task/run_bilateral_regrasp_v1.py', Path(monitor.__file__)):
        hashes[path.name] = sha(path)
    require(data['hashes'] == hashes and data['controller_sha256'] == old['controller_sha256'],
            'source mismatch')
    for field, spec in [('protocol', 'cut'), ('grip', 'grip'), ('control', 'tension'), ('recovery', 'regrasp')]:
        path = ROOT/f'config/task/bilateral_{spec}_v1.json'
        require(data[field] == read(path) and sha(path) == hashes[path.name], 'settings mismatch')
    for path in ('support', 'centre'):
        require(data[path+'_sha256'] == sha(folder/(path+'.npz')), 'sidecar mismatch')


def damage(folder, data):
    baseline = parent.DamageBaseline(read(folder/'uncut.json'))
    for n in tension.TARGETS:
        parent.check_table(baseline, read(folder/f'edges_{n}.json'), n)
    losses = parent.check_table(baseline, read(folder/'final.json'), 9)
    stats, moves = data['tissue'], data['moves']
    events = stats['cut_events']
    require(stats['torn'] == 0 and stats['cut']+stats['seam_releases'] == losses == 18
            and len(events) == 4 and sum(e['constraints'] for e in events) == stats['cut']
            and all(e['arm'] == 'psm2' and e['constraints'] > 0 and abs(e['from_angle']-.5) < 1e-6
                    and abs(e['to_angle']) < 1e-6 for e in events), 'damage attribution')
    ready = read(ROOT/'config/task/m5_v3_frozen_fixture_v1.json')['ready_q']
    require(len(moves) == 18 and all(m['accepted'] for m in moves) and moves[-1]['closed']
            and np.allclose(moves[-1]['q'], ready, atol=1e-6, rtol=0)
            and len(data['room_mm']) == 4 and min(data['room_mm']) > 0, 'cutter sequence')
    for phase in ['outside', 'open']+['release_'+str(i) for i in range(5)]:
        require(data['checkpoints'][phase]['counts'] == dict.fromkeys(ARMS, 0), 'residual grip')
    require(stats['grasped'] == dict.fromkeys(ARMS, 0) and guards(data['rcm']), 'release or RCM')
    return dict(dead_edges=losses, torn=stats['torn'], closures=len(events), rows=9,
                max_drift_mm=max(s['max_drift_m'] for s in data['rcm'])*1000,
                preload_transport_mm={a: parent.check_mesh(folder, data, a) for a in ARMS})


def guards(stats):
    return len(stats) == 4 and all(s['failures'] == s['collision_blocks'] == 0
                                   and 0 <= s['max_drift_m'] <= .0005 for s in stats)


def verify_stop(folder, nominal):
    """An open blade must stay motionless. This is never a completed cut."""
    data = read(folder/'result.json')
    registration(folder, data, 'open_drop')
    spec = data['stop_check']
    require(spec == read(folder/'protocol.json')['stop_check'] and spec['arm'] == 'psm3'
            and spec['after_step'] == 161 and spec['open_rad'] == .075 and spec['cutter_rad'] == .5,
            'stop challenge registration')
    entries = data['monitor']
    alarm, hold = entries[-1], data['hold']
    require(len(entries) == 162 and len(data['tracking']) == 161 and not data['events']
            and not data['decisions'] and len(data['moves']) == 2 and guards(data['rcm']), 'unexpected motion')
    require(alarm['stage'] == 'alarm' and alarm['step_before'] == 161 and alarm['closures'] == 0
            and abs(alarm['time_s']-entries[-2]['time_s']-.05) < 1e-8 and alarm['time_s'] == hold['time_s']
            and np.allclose(alarm['blade_rad'], .5, atol=1e-6, rtol=0)
            and np.allclose(alarm['cutter_q'], data['moves'][-1]['q'], atol=1e-6, rtol=0)
            and all(alarm[k] == hold[k] for k in ('blade_rad', 'cutter_q')), 'late or moving stop')
    require(read(folder/'uncut.json') == read(folder/'final.json') and data['tissue']['torn'] == 0
            and not data['tissue']['cut_events'] and data['tissue']['cut'] == 0, 'damage before stop')
    with np.load(folder/'support.npz', allow_pickle=False) as raw, np.load(nominal/'support.npz', allow_pickle=False) as ref:
        for key in ('nodes', 'tcp'):
            require(len(raw[key]) == 162 and np.array_equal(raw[key][:-1], ref[key][:161]), 'stop prefix')
        for j, (a, sign) in enumerate(ARMS.items()):
            initial = monitor.reference(data['checkpoints']['closed']['contacts'][a])
            retained = set(initial)
            for frame in entries[:-1]:
                retained.intersection_update(c['node'] for c in frame['contacts'][a])
                require(len(retained) >= 3 and frame['health'][a]['state'] == 'stable', 'early loss')
            actual = monitor.measure(raw['nodes'][-1], raw['tcp'][-1, j], alarm['contacts'][a],
                                     initial, retained, sign*raw['u'], raw['v'], 0 if sign == 1 else -1,
                                     data['grip']['layer_m'], 3, 2.5, data['recovery']['slip_mm'])
            require(actual == alarm['health'][a] and actual['state'] == ('lost' if a == 'psm3' else 'stable'),
                    'wrong loss at stop')
    return dict(verified=True, completed_cut=False, arm='psm3', blade_rad=.5, active_steps=161,
                alarm_step=162, steps_after_alarm=0, closures=0, lost_edges=0, regrasp_attempts=0,
                result_sha256=sha(folder/'result.json'), support_sha256=data['support_sha256'])


def feedback(data, centre, rest, u):
    frames = data['tracking']
    closures = [f['closures'] for f in frames]
    require(closures == [0]*176+[1]*71+[2]*71+[3]*71+[4]*53, 'closure schedule')
    control = data['control']
    strains = tension.recompute(centre, rest, np.array(closures), control['sentinel_row'])
    for name, values in zip(('strain', 'fixed_strain'), strains):
        require(np.allclose(values, [f[name] for f in frames], atol=1e-10, rtol=0), 'strain replay')
    schedule = [(start+t, t, c) for c, start in enumerate((184, 255, 326, 397), 1)
                for t in control['review_ticks']]
    require(len(data['decisions']) == len(schedule), 'feedback count')
    pull, cursor = .2, 0
    origins = data['origins'].copy()
    for step, frame in enumerate(frames, 1):
        require(frame['pull_mm'] == pull and (.02 if frame['closures'] else .04) <= frame['strain'] <= .25,
                'pull or strain band')
        if data['events'] and step == data['recovery']['injection_after_step']+1:
            event = data['events'][0]
            origins[event['arm']] = event['origin']
        if cursor == len(schedule) or step != schedule[cursor][0]:
            continue
        item = data['decisions'][cursor]
        require((item['step'], item['tick'], item['closures']) == schedule[cursor]
                and frame['phase'] == 'review_'+str(tension.TARGETS[item['closures']-1])
                and frame['tick'] == item['tick'], 'feedback schedule')
        expected = tension.decision(control, 'feedback', pull, frame['strain'])
        require(all(item[k] == value for k, value in expected.items()), 'feedback replay')
        tension.check_motion(item, origins, u)
        pull = item['after_mm']
        cursor += 1
    require(cursor == 20, 'incomplete feedback')


def check_snapshot(folder, data, phase, arm, nodes, tcp, row):
    with np.load(folder/f'{arm}_{phase}.npz', allow_pickle=False) as s:
        require(np.array_equal(s['nodes'], nodes.reshape(-1, 3)) and np.array_equal(s['tcp'], tcp),
                'snapshot mismatch')
        meshes = [(s[k], s[k+'_faces']) for k in ('yaw_ref1_respondable_visual', 'yaw_ref2_respondable_visual')]
        contacts = data['checkpoints'][phase]['contacts'][arm]
        require(row['contacts'][arm] == contacts, 'snapshot contacts')
        parent.audit.verify(s['nodes'], s['tcp'], *meshes, contacts, data['grip']['layer_m'], 3)
        depth = parent.audit.edge_depths(nodes[:, 0 if ARMS[arm] == 1 else -1],
                                         s['nodes'][[c['node'] for c in contacts]], ARMS[arm]*s['u'], s['v'])
        require(depth.max() >= 2.5, 'reacquisition too shallow')
        return float(depth.max())


def check_pause(folder, data, nodes, tcp, rest, u, v):
    policy = data['recovery']
    challenge = policy['scenarios'][data['scenario']]
    require(len(data['events']) == int(bool(challenge)), 'unexpected alarm count')
    if not challenge:
        require(len(nodes) == 442 and data['centre_sha256'] == read(PARENT)['feedback']['centre_sha256'],
                'nominal trajectory changed')
        return None
    event = data['events'][0]
    a = challenge['arm']
    j = list(ARMS).index(a)
    start, closed, end = (event[k] for k in ('start', 'reclosed', 'end'))
    frames = data['monitor']
    alarm = frames[start]['health'][a]
    require(event['arm'] == a and event['resumed'] and alarm == event['alarm']
            and alarm['state'] == challenge['expected'] and start == policy['injection_after_step']
            and len(nodes) == 442+end-start+1, 'wrong detection or interval')
    pull = data['tracking'][start-1]['pull_mm']
    increments = max(1, int(np.ceil(pull/data['control']['max_step_mm'])))
    stages = ['alarm']+['open']*2+['withdraw']*14+['locate']*2+['enter']*8+['close']*8
    require(closed == start+len(stages)-1, 'unexpected reclosure schedule')
    stages += ['reload']*(2*increments)+['settle']*policy['stable_steps']
    require([f['stage'] for f in frames[start:end+1]] == stages, 'recovery sequence')
    require(np.allclose(frames[start]['blade_rad'], 0, atol=1e-6, rtol=0), 'open at alarm')
    opening = frames[start]['contacts'][a]
    delta = tcp[start, j, :, 3]-tcp[start-1, j, :, 3]
    if challenge['expected'] == 'slip':
        require(len(opening) >= 3 and np.linalg.norm(delta-.001*v*challenge['offset_v_mm']) < 1e-5,
                'incorrect slip challenge')
    else:
        require(not opening and np.linalg.norm(delta) < 1e-6, 'incorrect loss challenge')
    origin = np.asarray(event['origin'])
    cfg = data['grip']['arms'][a]
    side = ARMS[a]*u
    edge = nodes[start+16, 6:8, 0 if ARMS[a] == 1 else -1].mean(0)
    expected = edge+.001*(cfg['shift_mm']*v-.05*np.cross(u, v)+cfg['depth_mm']*side)
    require(np.linalg.norm(origin-expected) < 1e-8, 'stale edge estimate')
    open_rad = data['grip']['open_rad']
    angles = [challenge.get('open_rad', cfg['close_rad'])]+[open_rad]*26
    angles += list(np.repeat([.035, .020, .016, cfg['close_rad']], 2))
    angles += [cfg['close_rad']]*(end-closed)
    other = list(ARMS)[1-j]
    for k in range(start, end+1):
        frame = frames[k]
        require(frame['closed'] and frame['closures'] == frame['blade_events'] == 2
                and np.allclose(frame['cutter_q'], data['moves'][0]['q'], atol=1e-6, rtol=0)
                and frame['unchanged'] and frame['torn'] == 0 and guards(frame['rcm']), 'unsafe pause')
        require(np.allclose(tcp[k, 1-j], tcp[start-1, 1-j], atol=1e-6, rtol=0), 'supporting tool moved')
        for arm, rad in ((a, angles[k-start]), (other, data['grip']['arms'][other]['close_rad'])):
            require(len(frame['jaw_rad'][arm]) == 2 and np.allclose(frame['jaw_rad'][arm], rad, atol=1e-6, rtol=0),
                    'unexpected aperture')
        strain = np.median(np.linalg.norm(nodes[k, 7:13, 12]-nodes[k, 7:13, 11], axis=1)/rest[7:13]-1)
        require(.02 <= strain <= .25 and abs(strain-frame['strain']) < 1e-10, 'pause strain')
        if frame['stage'] in ('open', 'withdraw', 'locate', 'enter'):
            require(not frame['contacts'][a], 'compression with open jaws')
        if k >= closed:
            distance = pull*min(1, (k-closed+1)//2/increments)
            require(np.linalg.norm(tcp[k, j, :, 3]-origin+.001*distance*side) < 1e-5, 'reload motion')
    depths = {}
    for phase, k in [('reclosed', closed), ('recovered', end)]:
        for index, arm in enumerate(ARMS):
            depth = check_snapshot(folder, data, phase, arm, nodes[k], tcp[k, index], frames[k])
            if arm == a:
                depths[phase] = depth
    ids = frames[end]['health'][a]['retained']
    shifts = (nodes[end]-nodes[closed]).reshape(-1, 3)[ids]@(-side)
    transport = float(np.median(shifts)*1000)
    before, after = data['tracking'][start-1]['strain'], frames[end]['strain']
    require(len(ids) >= policy['minimum_nodes'] and ids == event['retained'] and pull == event['pull_mm']
            and transport >= .8*pull and abs(event['transport_mm']-transport) < 1e-9, 'reload traction')
    require(before == event['strain_before'] and after == event['strain_after']
            and abs(before-after) <= policy['strain_recovery_tolerance'], 'strain not recovered')
    return dict(arm=a, alarm=alarm['state'], drift_mm=alarm['drift_mm'], contacts_at_alarm=len(opening),
                extra_steps=end-start+1, new_nodes=len(event['new_ids']), retained=len(ids),
                depths_mm=depths, pull_mm=pull, transported_mm=transport, strain_before=before, strain_after=after,
                stable_steps=policy['stable_steps'], resumed=True)


def replay(data, nodes, tcp, u, v, centre):
    records, policy = data['monitor'], data['recovery']
    n = len(records)
    require(nodes.shape == (n, 14, 24, 3) and tcp.shape == (n, 2, 3, 4), 'support sidecar shape')
    closed = data['checkpoints']['closed']
    refs = {a: monitor.reference(cs) for a, cs in closed['contacts'].items()}
    common = {a: set(ref) for a, ref in refs.items()}
    event = data['events'][0] if data['events'] else None
    active = 0
    minimum = dict.fromkeys(ARMS, float('inf'))
    peak = dict.fromkeys(ARMS, 0.)
    for k, record in enumerate(records):
        require(abs(record['time_s']-closed['t']-(k+1)*.05) < 1e-8 and record['step_before'] == active,
                'unobserved physics step')
        paused = event is not None and event['start'] <= k <= event['end']
        if not paused:
            frame = data['tracking'][active]
            require(record['stage'] == 'active' and frame['time_s'] == record['time_s']
                    and frame['closures'] == record['closures']
                    and np.array_equal(nodes[k, :, 11:13], centre[active]), 'active frame mismatch')
        for j, (a, sign) in enumerate(ARMS.items()):
            contacts = record['contacts'][a]
            h = monitor.measure(nodes[k], tcp[k, j], contacts, refs[a], common[a], sign*u, v,
                                0 if sign == 1 else -1, data['grip']['layer_m'], policy['minimum_nodes'],
                                data['protocol']['depth_min_mm'], policy['slip_mm'])
            require(h == record['health'][a], 'health replay mismatch')
            if paused and a == event['arm'] and k <= event['reclosed']:
                if k == event['start']:
                    require(sorted(common[a]) == event['previous_ids'], 'old support history')
                if k == event['reclosed']:
                    refs[a] = monitor.reference(contacts)
                    common[a] = set(refs[a])
                    require(sorted(common[a]) == event['new_ids'], 'new support history')
                continue
            require(h['state'] == 'stable', 'unaddressed alarm')
            common[a].intersection_update(h['retained'])
            minimum[a] = min(minimum[a], h['deepest_mm'])
            peak[a] = max(peak[a], h['drift_mm'])
            if not paused:
                require(frame[a]['ids'] == [c['node'] for c in contacts]
                        and abs(h['deepest_mm']-frame[a]['deepest_mm']) < 1e-9, 'support replay')
                if active == 127:
                    require(sorted(common[a]) == data['preload_ids'][a], 'preload continuity')
        active += int(not paused)
    require(active == 442 and {a: sorted(s) for a, s in common.items()} == data['continuous_ids'],
            'final support mismatch')
    return dict(observed_steps=n, active_steps=active, min_deepest_mm=minimum, peak_stable_drift_mm=peak,
                final_epoch_nodes={a: len(s) for a, s in common.items()})


def verify(folder, name):
    data = read(folder/'result.json')
    registration(folder, data, name)
    mechanics = damage(folder, data)
    with np.load(folder/'centre.npz', allow_pickle=False) as s:
        centre, rest = s['centre'], s['rest']
    with np.load(folder/'support.npz', allow_pickle=False) as s:
        nodes, tcp, u, v = s['nodes'], s['tcp'], s['u'], s['v']
    with np.load(folder/'psm1_loaded.npz', allow_pickle=False) as s:
        require(np.array_equal(u, s['u']) and np.array_equal(v, s['v']), 'sheet axes')
    feedback(data, centre, rest, u)
    pause = check_pause(folder, data, nodes, tcp, rest, u, v)
    history = replay(data, nodes, tcp, u, v, centre)
    return dict(verified=True, result_sha256=sha(folder/'result.json'), protocol_sha256=sha(folder/'protocol.json'),
                support_sha256=data['support_sha256'], centre_sha256=data['centre_sha256'],
                mechanics=mechanics, monitoring=history, recovery=pause, ready_strain=data['tracking'][-1]['strain'])


def verify_set(root):
    spec = read(SPEC)
    runs = {name: verify(root/name, name) for name in spec['scenarios']}
    stop = verify_stop(root/'open_drop', root/'nominal')
    start = spec['injection_after_step']
    with np.load(root/'nominal/support.npz', allow_pickle=False) as ref:
        for name in ('slip', 'drop'):
            with np.load(root/name/'support.npz', allow_pickle=False) as trial:
                for key in ('nodes', 'tcp'):
                    require(np.array_equal(ref[key][:start], trial[key][:start]), 'different start: '+key)
    return dict(verified=True, protocol=spec['id'], spec_sha256=sha(SPEC), verifier_sha256=sha(Path(__file__)),
                matched_steps=start, sources=read(root/'nominal/result.json')['hashes'], runs=runs, stop_check=stop)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    report = json.dumps(verify_set(a.root), indent=2, allow_nan=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open('x', encoding='utf-8', newline='\n') as handle:
            handle.write(report+'\n')
    print(report)
