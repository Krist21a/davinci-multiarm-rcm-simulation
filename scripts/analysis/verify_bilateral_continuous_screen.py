"""Phase 2.9 comparison including verified stops before the fourth advance or closure.

The pilot verifier is frozen. Completed runs still go through that verifier unchanged.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import verify_bilateral_continuous_v1 as audit
from verify_bilateral_continuous_v1 import ARMS, START, grid, mp, old, original, prior, read, require, run, sha, stops


def prefix_support(d, nodes, tcp, u, v, centre):
    frames, e = d['monitor'], d['events'][0]
    n = len(frames)
    count = 374 if d['phase'] == 'align_9' else 389
    require(nodes.shape == (n, 14, 24, 3) and tcp.shape == (n, 2, 3, 4)
            and n == count+e['end']-e['start']+1, 'missing motion records')
    closed = d['checkpoints']['closed']
    refs = {a:prior.monitor.reference(closed['contacts'][a]) for a in ARMS}
    common = {a:set(r) for a, r in refs.items()}
    active = 0
    for k, f in enumerate(frames):
        paused = e['start'] <= k <= e['end']
        require(abs(f['time_s']-closed['t']-(k+1)*.05) < 1e-8 and f['step_before'] == active,
                'unobserved frame')
        if not paused:
            sample = d['tracking'][active]
            require(f['stage'] == 'active' and f['time_s'] == sample['time_s']
                    and f['closures'] == sample['closures'] and np.array_equal(nodes[k, :, 11:13], centre[active]),
                    'invalid active sample')
        for j, (arm, sign) in enumerate(ARMS.items()):
            cs = f['contacts'][arm]
            h = prior.monitor.measure(nodes[k], tcp[k, j], cs, refs[arm], common[arm], sign*u, v,
                                     0 if sign == 1 else -1, d['grip']['layer_m'], 3, 2.5, .15)
            require(h == f['health'][arm], 'support history mismatch')
            if paused and arm == e['arm'] and k <= e['reclosed']:
                if k == e['start']:
                    require(sorted(common[arm]) == e['previous_ids'], 'wrong original reference')
                if k == e['reclosed']:
                    refs[arm] = prior.monitor.reference(cs)
                    common[arm] = set(refs[arm])
                    require(sorted(common[arm]) == e['new_ids'], 'incorrect reclosure reference')
                continue
            require(h['state'] == 'stable', 'unsupported motion')
            common[arm].intersection_update(h['retained'])
            if not paused:
                require(sample[arm]['ids'] == [c['node'] for c in cs]
                        and abs(sample[arm]['deepest_mm']-h['deepest_mm']) < 1e-9, 'incorrect tracking')
                if active == 127:
                    require(sorted(common[arm]) == d['preload_ids'][arm], 'preload continuity')
        active += int(not paused)
    require(active == len(centre) == len(d['tracking']) == count, 'wrong stop step')
    return dict(observed_steps=n, active_steps=active, final_epoch_nodes={a:len(c) for a,c in common.items()})


def failed_endpoint(points, v, opened, record, tip):
    first, before, after, final = points[[opened-18, opened-3, opened, opened+15]]
    forecast = np.linalg.norm(6*after-5*before-first)*1000
    require(record['refreshed'] and forecast >= .05 and np.linalg.norm(first-after) < .00005
            and abs(forecast-record['forecast_mm']) < 1e-8 and record['row'] == 9
            and record['opening_frame'] == opened and record['closure_frame'] == opened+15,
            'unexpected failed refresh')
    start = first-.002*v
    delta = after-start
    target = start+delta*min(1.,.002/np.linalg.norm(delta))
    require(np.allclose(record['target_m'],target,atol=1e-11,rtol=0) and np.linalg.norm(tip-target)<1e-6
            and np.linalg.norm(tip-record['tip_m'])<1e-5, 'unverified failed approach')
    errors = [np.linalg.norm(final-x)*1000 for x in (first, target, record['tip_m'])]
    keys = ['original_drift_mm','residual_mm','tip_error_mm']
    require(errors[1] >= .05 and all(abs(record[k]-x)<1e-8 for k,x in zip(keys,errors)),
            'unverified target rejection')
    return {key:float(x) for key,x in zip(keys,errors)}


def stop_damage(folder, d, nodes, v):
    advanced = d['phase'] == 'advance_9'
    require('ready' not in d['checkpoints'] and 'continuous_ids' not in d and len(d['moves']) == 14+advanced
            and all(m['accepted'] for m in d['moves']) and d['moves'][-1]['closed'] != advanced
            and len(d['room_mm']) == 3 and min(d['room_mm']) > 0, 'unexpected advance or release')
    baseline = prior.parent.DamageBaseline(read(folder/'uncut.json'))
    aims = d['multipoint']['aims']
    stats = d['tissue']
    events = stats['cut_events']
    require(len(aims) == 3+advanced and len(events) == 3 and sum(e['constraints'] for e in events) == stats['cut']
            and all(e['arm'] == 'psm2' and e['constraints'] > 0 and abs(e['from_angle']-.5)<1e-6
                    and abs(e['to_angle'])<1e-6 for e in events)
            and stats['cut']+stats['seam_releases'] == 14 and not stats['torn']
            and not (folder/'edges_9.json').exists()
            and read(folder/'final.json') == read(folder/'edges_7.json'), 'unexpected damage')
    fk = run.base.CutterFK(**{k:np.array(x) if isinstance(x, list) else x
                             for k,x in read(run.base.FK)['calibration'].items()})
    active = [i for i,f in enumerate(d['monitor']) if f['stage'] == 'active']
    phases = [f['phase'] for f in d['tracking']]
    for j, row in enumerate((3, 5, 7, 9)):
        start = active[phases.index('align_'+str(row))]-1
        opened = start+(33 if j == 0 else 18)
        points = (nodes[:, row-1, 11]+nodes[:, row, 12])/2-.0001*v
        limit = d['protocol']['max_advance_mm'][j]
        first = d['moves'][1+4*j]
        require(first['closed'] and np.linalg.norm(fk.pose(first['q'])[:, 3]-(points[start]-.001*limit*v))<1e-6,
                'incorrect cutter approach')
        if row == 9:
            require(opened+15*advanced == len(nodes)-1 and d['tracking'][-1]['tick']==(15 if advanced else 18),
                    'stop timing')
            before, after = np.linalg.norm(points[[opened-3, opened]]-points[start], axis=1)*1000
            stop = dict(row=row, opening_frame=opened, before_open_mm=float(before), after_open_mm=float(after))
            if advanced:
                tip = fk.pose(d['moves'][-1]['q'])[:,3]
                stop.update(failed_endpoint(points, v, opened, aims[-1], tip))
            else:
                require(after >= .05, 'target not stale at stop')
            return stop
        prior.parent.check_table(baseline, read(folder/f'edges_{row}.json'), row)
        end = opened+15
        item = aims[j]
        require((item['row'],item['opening_frame'],item['closure_frame']) == (row,opened,end),
                'wrong closure time')
        target = mp.check_endpoint(points[[start,opened-3,opened,end]],v,limit,item)
        move = d['moves'][2+4*j]
        tip = fk.pose(move['q'])[:,3]
        require(not move['closed'] and np.linalg.norm(tip-target)<1e-6
                and np.linalg.norm(tip-item['tip_m'])<1e-5, 'cutter tip mismatch')


def verified_stop(folder, batch, pin, reference):
    d = audit.registration(folder, batch, pin)
    require((d['phase'],d['error']) in [('align_9','stale before advance'),
                                        ('advance_9','stale target at closure')] and not d['passed']
            and d['slot']['fault'] == 'slip' and len(d['events']) == 1, 'unsupported stop')
    with np.load(folder/'support.npz', allow_pickle=False) as z:
        nodes,tcp,u,v = z['nodes'],z['tcp'],z['u'],z['v']
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre,rest = z['centre'],z['rest']
    prev = reference.get(folder.name)
    prefix = old.prefix(folder, d, nodes, tcp)
    shift = d['grip']['arms']['psm3']['shift_mm']
    with np.load(folder/'psm3_entry.npz') as z, np.load(folder.parent/'nominal'/'psm3_entry.npz') as ref:
        require(np.linalg.norm((z['tcp'][:,3]-ref['tcp'][:,3])*1000-(shift-3.25)*v)<.01
                and np.array_equal(u,z['u']) and np.array_equal(v,z['v']), 'entry readback')
    require(prefix['steps'] == START and (not prev or shift != 3.25 or prefix == prev['prefix'])
            and np.allclose(d['inward'], u, atol=1e-12, rtol=0), 'unmatched preparation')
    setup = original.verify_setup(folder, d, nodes, tcp, u, v)
    loaded,support = grid.initial_support(folder,dict(d,grip=d['effective_grip']))
    require(loaded and setup['accepted'], 'failed setup')
    trace = old.depth_trace(d, nodes, u, v)
    actual = audit.check_reentry(folder, d, nodes, u, v, trace, batch['prior']['extension'])
    current = dict(d, grip=actual)
    signals = mp.alarm_flags(d)
    challenge = grid.check_challenge(current, nodes, tcp, v)
    require(challenge and challenge['detected'] and len(signals) == 1 and signals[0]['signals']['slip']
            and signals[0]['frame'] == START and signals[0]['arm'] == 'psm1', 'unverified intervention')
    restored = grid.recovery(folder, current, challenge, nodes, tcp, rest, u, v)
    require(restored and restored == stops.physical_pause(folder,current,challenge,nodes,tcp,rest,u,v),
            'unverified recovery')
    history = prefix_support(current, nodes, tcp, u, v, centre)
    samples = audit.deep_samples(d, nodes, tcp, u, v)
    stops.feedback_prefix(current, centre, rest, u)
    require(len(d['decisions']) == 15, 'feedback count')
    active = [i for i,f in enumerate(d['monitor']) if f['stage'] == 'active']
    for item in d['decisions']:
        k = item['step']-1
        f = d['tracking'][k]
        _, capped = audit.rate(current, item, samples[active[k]], k>=START, f['pull_mm'], f['strain'])
        require(not capped, 'unexpected intervention before stop')
    end = stop_damage(folder, d, nodes, v)
    hold = mp.hold_window(folder, d, nodes, tcp, u, v)
    slot = d['slot']
    return dict(name=folder.name, group='development' if prev else 'holdout', fault='slip',
                layer_mm=slot['layer_m']*1000, friction=slot['friction'], depth_mm=slot['depth_mm'],
                offset_v_mm=slot['offset_v_mm'], psm3_shift_mm=shift,
                outcome=d['outcome'], rejection=d['error'], phase=d['phase'],
                completed=False, prefix=prefix, support_sha256=d['support_sha256'],
                protocol_sha256=sha(folder/'protocol.json'), result_sha256=sha(folder/'result.json'),
                centre_sha256=d['centre_sha256'], replicated=False, previous_released=prev['released'] if prev else None,
                previous_continuous=all(prev['hold'][a]['min_deep']>=2 for a in ARMS) if prev else None,
                initial_grip=True, initial=support, setup=setup, physical_recovery=restored, primary='slip',
                signal_hit=True, multi_pass=False, released=False, continuous_pass=False, history=history,
                closures=3, stop=end, hold=hold, plan=d['multipoint']['plan'], aim=d['multipoint']['aims'],
                alarms=signals, feedback=dict(limited=[], late_mae=None),
                pre_below_two={a:sum(len(row[a])<2 for row in samples[:START]) for a in ARMS},
                **{a+'_second_margin_mm':audit.second_margin(samples[hold['start_frame']:],a) for a in ARMS})


def verify(root, pilot):
    batch = read(root/'registration.json')
    require(batch == run.manifest(pilot), 'unregistered trial or source drift')
    require(batch['stage'] == 'comparison' and read(pilot)['verifier_sha256'] == sha(Path(audit.__file__)),
            'unverified pilot scoring code')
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
    rows = []
    for name in batch['cases']:
        folder = root/name
        raw = read(folder/'result.json')
        scorer = verified_stop if raw.get('error') in ('stale before advance','stale target at closure') else audit.score
        rows.append(scorer(folder, batch, pin, prior_rows))
    summary = audit.summarize(rows, batch)
    return dict(id=batch['study']['id'], stage=batch['stage'], batch_sha256=pin,
                parent_sha256=sha(run.PARENT), pilot_sha256=batch.get('pilot_sha256'),
                pilot_verifier_sha256=sha(Path(audit.__file__)),
                verifier_sha256=sha(Path(__file__)), evidence_verified=True, **summary, cases=rows)


def flat_row(r):
    row = audit.flat_row(r)
    row['closures'] = r['closures']
    row['observed_steps'] = r['history']['observed_steps'] if 'history' in r else None
    row['stop_before_open_mm'] = r.get('stop', {}).get('before_open_mm')
    row['stop_after_open_mm'] = r.get('stop', {}).get('after_open_mm')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--pilot', type=Path, required=True)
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
