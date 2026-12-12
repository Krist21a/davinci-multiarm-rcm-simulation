"""Mechanical evidence for incomplete paths and unexpected alarms on the combined screen."""
import numpy as np

from verify_bilateral_regrasp_v1 import ARMS, monitor, parent, read, require, guards, tension, check_snapshot
from verify_bilateral_adaptive_v2 import target_drift, TOLERANCE_MM


def physical_pause(folder, data, alarm, nodes, tcp, rest, u, v):
    """Audit actual motion even when the prescribed slip label was not observed.

    This separate mechanical observation never confers a protocol recovery.
    """
    require(alarm and alarm['start'] == 285 and len(data['events']) == 1, 'missing physical intervention')
    e = data['events'][0]
    arm = alarm['arm']
    j = list(ARMS).index(arm)
    other = list(ARMS)[1-j]
    start = e['start']
    frames = data['monitor']
    closed = start+34
    done = e['resumed']
    end = e['end'] if done else len(frames)-1
    pull = data['tracking'][start-1]['pull_mm']
    require(start == 285 and e['arm'] == arm and e['alarm'] == frames[start]['health'][arm]
            and e['alarm']['state'] == alarm['alarm'] and e['alarm']['state'] != 'stable'
            and pull > 0 and pull == e['pull_mm'], 'missing first-step alarm or pull')
    count = int(np.ceil(pull/data['control']['max_step_mm']))
    stages = ['alarm']+['open']*2+['withdraw']*14+['locate']*2+['enter']*8+['close']*8
    stages += ['reload']*(2*count)+['settle']*30
    length = end-start+1
    require(35 <= length <= len(stages) and (not done or length == len(stages))
            and [f['stage'] for f in frames[start:end+1]] == stages[:length], 'pause chronology')
    cfg = data['grip']['arms'][arm]
    side = ARMS[arm]*u
    edge = nodes[start+16, 6:8, 0 if ARMS[arm] == 1 else -1].mean(0)
    origin = edge+.001*(cfg['shift_mm']*v-.05*np.cross(u, v)+cfg['depth_mm']*side)
    require(np.linalg.norm(origin-e['origin']) < 1e-8, 'regrasp from stale edge')
    first = data['recovery']['scenarios'][data['scenario']].get('open_rad', cfg['close_rad'])
    angles = [first]+[data['grip']['open_rad']]*26+list(np.repeat([.035, .020, .016, cfg['close_rad']], 2))
    angles += [cfg['close_rad']]*(end-closed)
    for k in range(start, end+1):
        frame = frames[k]
        require(frame['closures'] == frame['blade_events'] == 2 and frame['closed'] and frame['unchanged']
                and not frame['torn'] and guards(frame['rcm']) and frame['step_before'] == start
                and np.allclose(frame['cutter_q'], data['moves'][0]['q'], atol=1e-6, rtol=0), 'unsafe pause')
        require(np.allclose(tcp[k, 1-j], tcp[start-1, 1-j], atol=1e-6, rtol=0), 'support arm moved')
        for a, expected in [(arm, angles[k-start]), (other, data['grip']['arms'][other]['close_rad'])]:
            require(len(frame['jaw_rad'][a]) == 2 and np.allclose(frame['jaw_rad'][a], expected,
                    rtol=0, atol=1e-6), 'wrong aperture')
        if start < k <= start+26:
            require(not frame['contacts'][arm], 'jaw still loaded')
        if k >= closed:
            load = pull*min(1., (k-closed+1)//2/count)
            require(np.linalg.norm(tcp[k, j, :, 3]-origin+.001*load*side) < 1e-5, 'reload mismatch')
    band = slice(7, 13)
    xyz = nodes[start:end+1, band]
    strains = np.median(np.linalg.norm(xyz[:, :, 12]-xyz[:, :, 11], axis=-1)/rest[band]-1, axis=1)
    require(np.all((.02 <= strains) & (strains <= .25))
            and np.allclose(strains, [f['strain'] for f in frames[start:end+1]], atol=1e-10, rtol=0),
            'pause strain')
    require(e['reclosed'] == closed, 'wrong reclosure time')
    for i, a in enumerate(ARMS):
        check_snapshot(folder, data, 'reclosed', a, nodes[closed], tcp[closed, i], frames[closed])
    if not done:
        return None
    depths = {a:check_snapshot(folder, data, 'recovered', a, nodes[end], tcp[end, i], frames[end])
              for i, a in enumerate(ARMS)}
    ids = frames[end]['health'][arm]['retained']
    transport = float(np.median((nodes[end]-nodes[closed]).reshape(-1, 3)[ids]@(-side))*1000)
    before = data['tracking'][start-1]['strain']
    require(len(ids) >= 3 and ids == e['retained'] and abs(transport-e['transport_mm']) < 1e-9
            and transport >= .8*pull and before == e['strain_before']
            and abs(strains[-1]-e['strain_after']) < 1e-10 and abs(before-strains[-1]) <= .015,
            'recovery transfer or strain')
    return dict(steps=length, retained=len(ids), deepest_mm=depths[arm], pull_mm=pull, transport_mm=transport,
                strain_before=before, strain_after=float(strains[-1]))


def feedback_prefix(data, centre, rest, u):
    frames = data['tracking']
    n = len(frames)
    require(285 <= n <= 442 and centre.shape == (n, 14, 2, 3) and rest.shape == (14,) and np.all(rest > 0),
            'invalid recorded samples')
    schedule = [('preload', 128, 0)]
    for i, row in enumerate(tension.TARGETS):
        schedule.extend([('align_'+str(row), 33 if i == 0 else 18, i), ('advance_'+str(row), 15, i),
                         ('cut_'+str(row), 8, i+1), ('review_'+str(row), 30, i+1)])
    schedule.append(('return_ready', 15, 4))
    expected = [(phase, k+1, c) for phase, length, c in schedule for k in range(length)]
    require([(f['phase'], f['tick'], f['closures']) for f in frames] == expected[:n], 'wrong active sequence')
    ext = np.linalg.norm(centre[:, :, 1]-centre[:, :, 0], axis=2)/rest-1
    cfg = data['control']
    pull, origins, cursor = .2, data['origins'].copy(), 0
    event = data['events'][0]
    for i, f in enumerate(frames):
        if i == event['start']:
            origins[event['arm']] = event['origin']
        begin = (0, 3, 5, 7, 9)[f['closures']]+2
        strain = float(np.median(ext[i, begin:13]))
        require((.02 if f['closures'] else .04) <= strain <= .25 and abs(strain-f['strain']) < 1e-10
                and abs(ext[i, cfg['sentinel_row']]-f['fixed_strain']) < 1e-10 and f['pull_mm'] == pull,
                'inconsistent strain or pull')
        if not f['phase'].startswith('review_') or f['tick'] not in cfg['review_ticks']:
            continue
        item = data['decisions'][cursor]
        require((item['step'], item['tick'], item['closures']) == (i+1, f['tick'], f['closures']),
                'misplaced feedback')
        policy = tension.decision(cfg, 'feedback', pull, f['strain'])
        require(all(item[k] == val for k, val in policy.items()), 'feedback policy drift')
        tension.check_motion(item, origins, u)
        pull = item['after_mm']
        cursor += 1
    require(cursor == len(data['decisions']), 'unexplained feedback')


def support_prefix(data, nodes, tcp, centre, u, v):
    """Replay the full prefix, including the uncommitted fault sample at a hold."""
    frames = data['monitor']
    e = data['events'][0]
    start, closed, end = e['start'], e['reclosed'], e.get('end', len(frames)-1)
    grip = data['checkpoints']['closed']
    refs = {a:monitor.reference(grip['contacts'][a]) for a in ARMS}
    common = {a:set(ref) for a, ref in refs.items()}
    active = 0
    for k, f in enumerate(frames):
        require(abs(f['time_s']-grip['t']-(k+1)*.05) < 1e-8 and f['step_before'] == active, 'unobserved step')
        paused = start <= k <= end
        terminal = k == len(frames)-1
        for j, (arm, sign) in enumerate(ARMS.items()):
            cs = f['contacts'][arm]
            health = monitor.measure(nodes[k], tcp[k, j], cs, refs[arm], common[arm], sign*u, v,
                                     0 if sign == 1 else -1, data['grip']['layer_m'], 3, 2.5, .15)
            require(health == f['health'][arm], 'incorrect support report')
            if paused and arm == e['arm'] and k <= closed:
                if k == start:
                    require(sorted(common[arm]) == e['previous_ids'], 'inconsistent old reference')
                if k == closed:
                    refs[arm] = monitor.reference(cs)
                    common[arm] = set(refs[arm])
                    require(sorted(common[arm]) == e['new_ids'], 'incorrect new reference')
                continue
            if terminal and arm == e['arm']:
                require(health['state'] == 'weak' and health['deepest_mm'] < 2.5, 'unsupported weak stop')
                continue
            require(health['state'] == 'stable', 'unaddressed loss')
            common[arm].intersection_update(health['retained'])
            if not paused and not terminal:
                rec = data['tracking'][active][arm]
                require(rec['ids'] == [c['node'] for c in cs]
                        and abs(rec['deepest_mm']-health['deepest_mm']) < 1e-9, 'contact mismatch')
                if active == 127:
                    require(sorted(common[arm]) == data['preload_ids'][arm], 'preload history')
        if not paused and not terminal:
            step = data['tracking'][active]
            require(f['stage'] == 'active' and f['time_s'] == step['time_s'] and f['closures'] == step['closures']
                    and np.array_equal(centre[active], nodes[k, :, 11:13]), 'wrong active frame')
            active += 1
    require(active == len(centre), 'truncated tracking')
    return dict(observed_steps=len(nodes), active_steps=active)


def partial_stop(folder, data, nodes, tcp, u, v, centre, rest):
    """Verify a weak reloaded grasp or a second loss after a completed recovery."""
    feedback_prefix(data, centre, rest, u)
    history = support_prefix(data, nodes, tcp, centre, u, v)
    event = data['events'][0]
    records = data['monitor']
    last = records[-1]
    arm = event['arm']
    state = last['health'][arm]
    moves = data['moves']
    closures = last['closures']
    # LivePort appends moves only after tool_command returns. An interlock
    # inside the review interrupts that call. Verify the measured entrance
    # directly against the first closed entry, independent of the log tail.
    require(all(m['accepted'] for m in moves) and moves[0]['closed'] and moves[-1]['closed']
            and np.allclose(last['cutter_q'], moves[0]['q'], rtol=0, atol=1e-6), 'unverified stationary cutter')
    if event['resumed']:
        require(last['stage'] == 'alarm' and data['error'] == 'hold: cannot recover grip in this state'
                and data['phase'] == 'review_7' and closures == 3 and len(moves) == 12
                and data['tracking'][-1]['phase'] == 'review_7' and 15 <= data['tracking'][-1]['tick'] < 30
                and np.allclose(last['blade_rad'], 0., rtol=0, atol=1e-6), 'unexplained repeat alarm')
        gate = 'second_loss'
    else:
        require(data['error'].startswith(arm+' unstable during '+last['stage']+': ')
                and last['stage'] in ('reload', 'settle') and closures == 2
                and data['phase'] == 'review_5' and len(moves) == 9, 'unexplained regrasp failure')
        gate = last['stage']
    base = parent.DamageBaseline(read(folder/'uncut.json'))
    indices = [k for k, f in enumerate(records) if f['stage'] == 'active']
    phases = [f['phase'] for f in data['tracking']]
    checks = []
    targets = tension.TARGETS[:closures]
    for n in targets:
        parent.check_table(base, read(folder/f'edges_{n}.json'), n)
        start = indices[phases.index('align_'+str(n))]-1
        stop = indices[phases.index('advance_'+str(n))+14]
        delta = target_drift(nodes, n, start, stop)
        require(delta < TOLERANCE_MM, 'stale closure before stop')
        checks.append(dict(row=n, drift_mm=delta, stale=False))
    stats = data['tissue']
    cuts = stats['cut_events']
    require(len(cuts) == len(data['room_mm']) == closures and min(data['room_mm']) > 0
            and sum(c['constraints'] for c in cuts) == stats['cut']
            and stats['cut']+stats['seam_releases'] == 2*targets[-1]
            and all(c['arm'] == 'psm2' and c['constraints'] > 0 and abs(c['from_angle']-.5) < 1e-6
                    and abs(c['to_angle']) < 1e-6 for c in cuts)
            and read(folder/'final.json') == read(folder/f'edges_{targets[-1]}.json')
            and 'ready' not in data['checkpoints'], 'unexpected damage or release')
    return dict(failed_gate=gate, rejection=data['error'], history=history, aim=checks, rows=targets[-1],
                stop=dict(arm=arm, stage=last['stage'], depth_mm=state['deepest_mm'],
                          retained=len(state['retained']), step_before=last['step_before']))
