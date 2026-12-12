"""Verify multipoint planning and retain separate legacy, signal and mechanical tallies."""
import argparse
from copy import deepcopy
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

import verify_bilateral_combined_v1 as old
from verify_bilateral_combined_v1 import ARMS, START, grid, original, prior, read, require, sha, stops
import run_bilateral_multipoint_v1 as run


def projected_surface(vertices, faces, points, sign):
    """Barycentric surface interpolation in jaw XZ, independent of the planner's world rays."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    s, t = b-a, c-a
    det = s[:, 0]*t[:, 2]-s[:, 2]*t[:, 0]
    good = np.abs(det) > 1e-16
    y = np.full(len(points), np.nan)
    for i, p in enumerate(points):
        delta = p-a
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (delta[:, 0]*t[:, 2]-delta[:, 2]*t[:, 0])/det
            q = (delta[:, 2]*s[:, 0]-delta[:, 0]*s[:, 2])/det
        hit = good & (r >= -1e-9) & (q >= -1e-9) & (r+q <= 1+1e-9)
        if hit.any():
            surfaces = (a[:, 1]+r*s[:, 1]+q*t[:, 1])[hit]
            y[i] = surfaces.min() if sign == 1 else surfaces.max()
    return y


def reentry_plan(path, nodes, u, v, grip, spec):
    cfg = grip['arms']['psm1']
    edge = nodes[:, 0]
    origin = edge[6:8].mean(0)+.001*(cfg['shift_mm']*v-.05*np.cross(u, v))
    pts = nodes[:13].reshape(-1, 3)
    valid = np.flatnonzero((pts@v >= edge[0]@v) & (pts@v <= edge[-1]@v))
    depths = prior.parent.audit.edge_depths(edge, pts[valid], u, v)
    ids = valid[depths >= 2.5]
    with np.load(path, allow_pickle=False) as f:
        tcp = f['tcp']
        meshes = [((f[k]-tcp[:, 3])@tcp[:, :3], f[k+'_faces']) for k in run.grip.FACES]
    layer = grip['layer_m']
    def projected(mm):
        local = (pts[ids]-origin-.001*mm*u)@tcp[:, :3]
        hi, lo = [projected_surface(x, faces, local, sign) for (x, faces), sign in zip(meshes, (1, -1))]
        y = local[:, 1]
        possible = (hi > lo) & (hi-lo < layer) & (y <= hi+layer/2) & (y >= lo-layer/2)
        return ids[possible].tolist()
    mm = cfg['depth_mm']
    other = min(mm, spec['fallback_depth_mm'])
    a = projected(mm)
    b = projected(other) if mm != other else a
    return dict(current_mm=mm, alternative_mm=other, current_ids=a, alternative_ids=b,
                selected_mm=other if len(a) < 2 <= len(b) else mm)


def alarm_flags(data):
    signals = []
    for k, frame in enumerate(data['monitor']):
        if frame['stage'] != 'alarm':
            continue
        for arm, h in frame['health'].items():
            if h['state'] == 'stable':
                continue
            contact = bool(frame['contacts'][arm])
            flags = dict(lost=not contact, weak=contact and (len(h['retained']) < 3 or h['deepest_mm'] < 2.5),
                         slip=contact and h['drift_mm'] >= .15)
            primary = next((state for state in ('lost', 'weak', 'slip') if flags[state]), None)
            require(primary == h['state'], 'changed primary alarm')
            signals.append(dict(frame=k, arm=arm, primary=primary, signals=flags))
    require(signals == data['multipoint']['alarms'], 'simultaneous alarm mismatch')
    return signals


def regrasp(folder, data, spec, nodes, u, v, trace):
    info = data['multipoint']
    initial = data['effective_grip']
    if not data['events'] or data['events'][0]['arm'] != 'psm1':
        require('plan' not in info and not info['checks'] and 'regrasp_grip' not in data, 'unrequested replan')
        return initial
    event = data['events'][0]
    k = event['start']+16
    require(data['monitor'][k]['stage'] == 'withdraw' and not data['monitor'][k]['contacts']['psm1'],
            'planning on a loaded jaw')
    rec = reentry_plan(folder/'psm1_closed.npz', nodes[k], u, v, initial, spec)
    require(info['plan'] == rec, 'different geometry or re-entry choice')
    changed = deepcopy(initial)
    changed['arms']['psm1']['depth_mm'] = rec['selected_mm']
    require(changed == data['regrasp_grip'], 'extra policy change')
    checks = []
    for label, stage in [('reclosed', 'reclosed'), ('first_reload', 'first_reload'), ('settled', 'recovered')]:
        item = trace[label]
        checks.append(dict(stage=stage, frame=item['frame'], ids=sorted(item['deep'])))
    require(info['checks'] == checks and all(len(r['ids']) >= 2 for r in checks), 'inadequate deep contacts')
    return changed


def check_endpoint(points, v, limit, record):
    initial, before, after, actual = points
    forecast = float(np.linalg.norm(6*after-5*before-initial)*1000)
    refresh = forecast >= .05
    require(np.linalg.norm(after-initial) < .00005 and abs(forecast-record['forecast_mm']) < 1e-8
            and refresh == record['refreshed'], 'stale or inconsistent forecast')
    start = initial-v*.001*limit
    target = initial.copy()
    if refresh:
        delta = after-start
        target = after if np.linalg.norm(delta) <= limit*.001 else start+delta/np.linalg.norm(delta)*limit*.001
    require(np.allclose(target, record['target_m'], atol=1e-11, rtol=0)
            and np.linalg.norm(target-start)*1000 <= limit+1e-9 and (target-start)@v > 0,
            'endpoint outside stroke budget')
    tip = np.asarray(record['tip_m'])
    errors = dict(original_drift_mm=float(np.linalg.norm(actual-initial)*1000),
                  residual_mm=float(np.linalg.norm(actual-target)*1000),
                  tip_error_mm=float(np.linalg.norm(actual-tip)*1000))
    require(tip.shape == (3,) and all(abs(record[k]-x) < 1e-8 for k, x in errors.items())
            and max(errors['residual_mm'], errors['tip_error_mm']) < .05
            and np.linalg.norm(tip-target) < .00005, 'unverified closure')
    return target


def check_aim(data, nodes, v):
    frames = [f['phase'] for f in data['tracking']]
    ids = [k for k, f in enumerate(data['monitor']) if f['stage'] == 'active']
    require(len(ids) == len(frames), 'wrong step count')
    records = data['multipoint']['aims']
    require(len(records) == len(data['tissue']['cut_events']) == 4, 'wrong aim count')
    model = run.base.CutterFK(**{k: np.array(v) if isinstance(v, list) else v
                                for k, v in read(run.base.FK)['calibration'].items()})
    for j, row in enumerate((3, 5, 7, 9)):
        a = ids[frames.index('align_'+str(row))]-1
        b = ids[frames.index('advance_'+str(row))]-1
        c = ids[frames.index('cut_'+str(row))]-1
        item = records[j]
        require(b-a == (33 if j == 0 else 18) and c-b == 15
                and (item['row'], item['opening_frame'], item['closure_frame']) == (row, b, c),
                'incorrect refresh timing')
        samples = nodes[[a, b-3, b, c]]
        points = (samples[:, row-1, 11]+samples[:, row, 12])/2-.0001*v
        limit = data['protocol']['max_advance_mm'][j]
        target = check_endpoint(points, v, limit, item)
        m0, m1 = data['moves'][1+j*4:3+j*4]
        start_tip, end_tip = (model.pose(m['q'])[:, 3] for m in (m0, m1))
        require(m0['closed'] and not m1['closed']
                and np.linalg.norm(start_tip-(points[0]-.001*limit*v)) <= 1e-6
                and np.linalg.norm(end_tip-target) <= 1e-6
                and np.linalg.norm(end_tip-item['tip_m']) <= 1e-5, 'unmatched cutter FK')
    return records


def hold_window(folder, data, nodes, tcp, u, v):
    """Describe both arms continuously from reclosure to ready, before the release command.

    These post-hoc counts never change the registered three sample criterion.
    """
    start = data['events'][0]['reclosed'] if data['events'] else 0
    snapshot = 'reclosed' if data['events'] else 'closed'
    rows = data['monitor'][start:]
    result = dict(start_frame=start, frames=len(rows))
    for j, (arm, sign) in enumerate(ARMS.items()):
        deep = []
        deepest = []
        counts = []
        heights = []
        local = []
        for k, row in enumerate(rows, start):
            cs = row['contacts'][arm]
            ids = [c['node'] for c in cs]
            xyz = nodes[k].reshape(-1, 3)[ids]
            edge = nodes[k, :, 0 if sign == 1 else -1]
            depths = prior.parent.audit.edge_depths(edge, xyz, sign*u, v)
            counts.append(len(ids))
            deepest.append(float(max(depths, default=0.)))
            deep.append({i for i, x in zip(ids, depths) if x >= 2.5})
            pose = tcp[k, j]
            local.extend((xyz-pose[:, 3])@pose[:, :3])
            heights.extend((c['upper'], c['lower']) for c in cs)
        pts = np.asarray(local)
        with np.load(folder/f'{arm}_{snapshot}.npz', allow_pickle=False) as f:
            pose = f['tcp']
            surfaces = [projected_surface((f[key]-pose[:, 3])@pose[:, :3], f[key+'_faces'], pts, side)
                        for key, side in zip(run.grip.FACES, (1, -1))]
        require(np.allclose(np.column_stack(surfaces), heights, rtol=0, atol=1e-8),
                'closed mesh disagrees with recorded contacts')
        distances = np.concatenate([surfaces[0]-pts[:, 1], pts[:, 1]-surfaces[1]])
        thickness = data['grip']['layer_m']
        require(np.all((distances > 0) & (distances < thickness/2)), 'missing opposing compression')
        thin = [k for k, ids in enumerate(deep, start) if len(ids) < 2]
        spans = [len(list(items)) for low, items in groupby(len(ids) < 2 for ids in deep) if low]
        phase = None
        if thin:
            row = data['monitor'][thin[0]]
            phase = row['stage']
            if phase == 'active':
                phase = data['tracking'][row['step_before']]['phase']
        result[arm] = dict(min_contacts=min(counts), min_deep=min(map(len, deep)),
                           deep_throughout=sorted(set.intersection(*deep)), below_two_steps=len(thin),
                           min_deepest_mm=min(deepest), longest_below_two_steps=max(spans, default=0),
                           first_below_two_phase=phase,
                           first_below_two=thin[0] if thin else None, verified_contacts=sum(counts),
                           min_side_compression_mm=float((thickness/2-distances.max())*1000))
    return result


def score(folder, batch, pin, previous):
    d = old.registration(folder, batch, pin)
    with np.load(folder/'support.npz', allow_pickle=False) as z:
        nodes, tcp, u, v = z['nodes'], z['tcp'], z['u'], z['v']
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    with np.load(folder/'psm1_loaded.npz', allow_pickle=False) as z:
        require(np.array_equal(u, z['u']) and np.array_equal(v, z['v']), 'different material axes')
    prefix = old.prefix(folder, d, nodes, tcp)
    require(prefix == previous['prefix'] and prefix['steps'] == START, 'different pre-disturbance history')
    require(prior.guards(d['rcm']) and not d['tissue']['torn'] and len(nodes) == len(tcp) == len(d['monitor']),
            'mechanical fault or incomplete trajectory')
    setup = original.verify_setup(folder, d, nodes, tcp, u, v)
    initial = dict(d, grip=d['effective_grip'])
    loaded, support = grid.initial_support(folder, initial)
    require(loaded and setup['accepted'] and np.allclose(u, d['inward'], rtol=0, atol=1e-12), 'preload drift')
    trace = old.depth_trace(d, nodes, u, v)
    signals = alarm_flags(d)
    effective = dict(d, grip=regrasp(folder, d, batch['extension'], nodes, u, v, trace))
    challenge = grid.check_challenge(effective, nodes, tcp, v)
    restored = physical = None
    signal_hit = False
    if d['slot']['fault'] == 'nominal':
        require(not signals and not d['events'] and not challenge and d['passed'], 'false alarm')
    else:
        require(challenge and len(signals) == 1 and signals[0]['frame'] == START
                and signals[0]['arm'] == challenge['arm'], 'incorrect first alarm')
        expected = d['recovery']['scenarios'][folder.name]['expected']
        signal_hit = signals[0]['signals'][expected]
        require(signal_hit, 'missing registered disturbance signal')
        physical = stops.physical_pause(folder, effective, challenge, nodes, tcp, rest, u, v)
        require(physical and d['passed'] == challenge['detected'], 'unverified recovery or primary label')
        if challenge['detected']:
            restored = grid.recovery(folder, effective, challenge, nodes, tcp, rest, u, v)
            require(restored == physical, 'recovery mismatch')
        else:
            require(challenge['alarm'] == 'weak' and expected == 'slip'
                    and d['error'] == 'incorrect alarm or incomplete recovery', 'unexpected alarm mismatch')
    require(d['phase'] == 'complete', 'unexpected stop in '+folder.name)
    prior.feedback(effective, centre, rest, u)
    history = prior.replay(effective, nodes, tcp, u, v, centre)
    mechanics = prior.damage(folder, effective)
    hold = hold_window(folder, d, nodes, tcp, u, v)
    aim = check_aim(d, nodes, v)
    prior_target = all(r['original_drift_mm'] < .05 for r in aim)
    plan = d['multipoint'].get('plan')
    return dict(name=folder.name, control=previous['control'], fault=d['slot']['fault'],
                layer_mm=d['grip']['layer_m']*1000, friction=d['grip']['friction'],
                depth_mm=d['grip']['arms']['psm1']['depth_mm'], offset_v_mm=d['slot'].get('offset_v_mm'),
                setup=setup, initial_grip=loaded, initial=support, prefix=prefix, signals=signals,
                signal_hit=signal_hit, challenge=challenge, recovery=restored, physical_recovery=physical,
                plan=plan, changed_entry=bool(plan and plan['selected_mm'] != plan['current_mm']),
                deep_checks=d['multipoint']['checks'], contact_depths=trace, hold=hold, aim=aim,
                outcome=d['outcome'], rejection=d.get('error'),
                refreshed=any(r['refreshed'] for r in aim), frozen_target_ok=prior_target, released=True,
                completed=d['passed'], legacy_pass=prior_target and d['passed'],
                multi_pass=bool(not challenge or (physical and signal_hit)), history=history, mechanics=mechanics,
                previous_completed=previous['completed'], previous_released=previous['released'],
                previous_gate=previous.get('failed_gate'), previous_support_sha256=previous['support_sha256'],
                support_sha256=d['support_sha256'], replicated=d['support_sha256'] == previous['support_sha256'],
                result_sha256=sha(folder/'result.json'), protocol_sha256=sha(folder/'protocol.json'))


def summarize(rows):
    controls = [r for r in rows if r['control']]
    new = [r for r in rows if not r['control']]
    require(len(controls) == 4 and len(new) == 16 and len(set(r['name'] for r in rows)) == 20,
            'wrong denominators')
    for r in new:
        require(not r['recovery'] or (r['challenge'] and r['challenge']['detected'] and r['physical_recovery']),
                'strict recovery without matching primary label')
        require(not r['completed'] or (r['released'] and r['initial_grip'] and r['recovery']),
                'invalid completion')
        require(r['legacy_pass'] == (r['completed'] and r['frozen_target_ok']), 'incorrect fixed-plan tally')
        require(r['multi_pass'] == bool(r['released'] and r['initial_grip'] and r['physical_recovery']
                                        and r['signal_hit']), 'incorrect multi-signal tally')
    pairs = old.compare_pairs(new)
    require(len(pairs) == 8 and all(p['both_applied'] for p in pairs), 'missing matched perturbation')
    copies = sum(r['replicated'] and r['completed'] and r['released'] for r in controls)
    losses = [r for r in new if r['previous_gate'] in ('reload', 'second_loss')]
    repairs = sum(r['released'] and len(r['deep_checks']) == 3
                  and min(len(c['ids']) for c in r['deep_checks']) >= 2 for r in losses)
    kept = all(not r['previous_released'] or r['released'] for r in new)
    primary = copies == 4 and len(losses) == repairs == 3 and kept
    full = primary and all(r['multi_pass'] for r in new)
    comparison = dict(controls_reproduced=copies, matched_pairs=len(pairs), previous_depth_stops=len(losses),
                      repaired_depth_stops=repairs, retained_actions=kept, primary_target_met=primary,
                      full_target_met=full, previous_released=sum(r['previous_released'] for r in new),
                      previous_completed=sum(r['previous_completed'] for r in new),
                      identical_trajectory=sum(r['replicated'] for r in new))
    counts = {k:grid.fraction(sum(bool(r[k]) for r in new), len(new)) for k in
              ('initial_grip', 'signal_hit', 'physical_recovery', 'released', 'legacy_pass', 'multi_pass',
               'changed_entry', 'refreshed')}
    counts['compound_alarms'] = sum(any(s['signals']['weak'] and s['signals']['slip']
                                       for s in r['signals']) for r in new)
    counts['primary_labels_with_updated_aim'] = grid.counts(new)
    counts['posthoc_two_deep_every_frame'] = {
        a:grid.fraction(sum(r['hold'][a]['min_deep'] >= 2 for r in new), len(new)) for a in ARMS}
    counts['posthoc_both_two_deep_every_frame'] = grid.fraction(
        sum(all(r['hold'][a]['min_deep'] >= 2 for a in ARMS) for r in new), len(new))
    return dict(comparison=comparison, counts=counts, pairs=pairs, cases=rows)


def verify(root):
    batch = read(root/'registration.json')
    require(batch == run.manifest(), 'collection or parent drift')
    grid.check_sources(batch['parent']['parent']['previous'])
    parent = read(run.PARENT)
    require(parent['verifier_sha256'] == sha(Path(old.__file__))
            and parent['stop_verifier_sha256'] == sha(Path(stops.__file__)), 'Phase 2.7 verifier changed')
    reference = {c['name']:c for c in parent['cases']}
    outcomes = read(root/'outcomes.json')
    require(set(reference) == set(outcomes) == set(batch['cases']) == {p.name for p in root.iterdir() if p.is_dir()}
            and all(read(root/n/'result.json')['outcome'] == outcomes[n] for n in outcomes), 'incomplete grid')
    pin = sha(root/'registration.json')
    rows = [score(root/n, batch, pin, reference[n]) for n in batch['cases']]
    return dict(id=batch['extension']['id'], batch_sha256=pin, parent_summary_sha256=sha(run.PARENT),
                verifier_sha256=sha(Path(__file__)), evidence_verified=True, **summarize(rows))


def flat_row(r):
    row = {k:r[k] for k in ('name', 'control', 'layer_mm', 'friction', 'depth_mm', 'offset_v_mm',
                             'previous_gate', 'previous_released', 'previous_completed', 'changed_entry',
                             'refreshed', 'released', 'frozen_target_ok', 'legacy_pass', 'completed', 'multi_pass',
                             'replicated', 'outcome', 'rejection')}
    plan = r['plan'] or {}
    row['reentry_mm'] = plan.get('selected_mm')
    row['primary'] = (r['challenge'] or {}).get('alarm')
    row['signal_hit'] = r['signal_hit'] if r['challenge'] else None
    for flag in ('lost', 'weak', 'slip'):
        row[flag] = r['signals'][0]['signals'][flag] if r['signals'] else None
    for stage in ('reclosed', 'first_reload', 'settled', 'final'):
        item = r['contact_depths'].get(stage)
        row[stage+'_deep'] = len(item['deep']) if item else None
    row['reloaded_mm'] = (r['physical_recovery'] or {}).get('transport_mm')
    row['hold_frames'] = r['hold']['frames']
    for arm in ARMS:
        for key in ('min_contacts', 'min_deep', 'min_deepest_mm', 'below_two_steps',
                    'longest_below_two_steps', 'first_below_two_phase'):
            row[arm+'_'+key] = r['hold'][arm][key]
    for key in ('original_drift_mm', 'residual_mm', 'tip_error_mm'):
        row['max_'+key] = max(a[key] for a in r['aim'])
        row['last_'+key] = r['aim'][-1][key]
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    summary = verify(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run.base.write(args.out, summary)
    if args.csv:
        entries = [flat_row(r) for r in summary['cases']]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(entries[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
    print(summary['comparison'])
    print(summary['counts'])
