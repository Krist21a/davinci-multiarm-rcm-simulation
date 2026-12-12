"""Replay the Phase 2.7 factorial, keeping controls and paired perturbations separate."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

import verify_bilateral_adaptive_v2 as replay
from verify_bilateral_adaptive_v2 import ARMS, grid, original, prior, read, require, sha
import run_bilateral_combined_v1 as run
import bilateral_combined_stops as stops

START = 285


def expected_settings(name, slot):
    """Rebuild the fixture directly from the source configs, independently of the runner."""
    grip, recovery = read(run.live.grip.SPEC), read(run.live.SPEC)
    for key in ('layer_m', 'friction'):
        if key in slot:
            grip[key] = slot[key]
    if 'depth_mm' in slot:
        grip['arms']['psm1']['depth_mm'] = slot['depth_mm']
    fault = recovery['scenarios'][slot['fault']]
    if slot['fault'] == 'slip':
        fault['offset_v_mm'] = slot['offset_v_mm']
    recovery['scenarios'] = {name: fault}
    require(recovery['injection_after_step'] == START, 'review time changed')
    return grip, recovery


def registration(folder, batch, pin):
    name = folder.name
    slot = batch['cases'][name]
    grip, recovery = expected_settings(name, slot)
    initial, d = (read(folder/file) for file in ('protocol.json', 'result.json'))
    expected = dict(scenario=name, slot=slot, batch_sha256=pin, grip=grip, recovery=recovery,
                    mode='feedback', pull_m=.0002, adaptation=batch['adaptation'],
                    hashes=batch['parent']['parent']['previous']['sources'],
                    protocol=read(run.live.cut.SPEC), control=read(run.live.tension.SPEC))
    require(all(initial[k] == d[k] == value for k, value in expected.items()), 'unregistered input in '+name)
    require(initial['phase'] == 'start' and not initial['passed'] and initial['outcome'] == 'pending'
            and initial['setup'] == dict(steps=[], probes=[], actions=[])
            and not any(initial[k] for k in ('monitor', 'tracking', 'events', 'moves', 'decisions', 'checkpoints')),
            'nonempty initial evidence')
    require(d['outcome'] in ('completed', 'rejected') and d['passed'] == (d['outcome'] == 'completed')
            and d['passed'] == (d['phase'] == 'complete' and 'error' not in d), 'unscorable outcome')
    require(d['dedicated']['exited'] and d['dedicated']['ports_free']
            and d['controller_sha256'] == read(prior.PARENT)['feedback']['mechanics']['controller_sha256'],
            'simulator cleanup or physics mismatch')
    for kind, needed in [('support', d['monitor']), ('centre', d['tracking']), ('setup', d['setup']['steps'])]:
        path = folder/(kind+'.npz')
        require(path.exists() == bool(needed) == (kind+'_sha256' in d), 'missing or unexpected '+kind)
        if needed:
            require(sha(path) == d[kind+'_sha256'], 'changed '+kind)
    return d


def prefix(folder, d, nodes, tcp):
    """Fingerprint the entire shared preparation and trajectory before either sign is applied."""
    frames = min(len(nodes), START)
    digest = sha256()
    for key in ('entry', 'candidate_0', 'candidate_1', 'closed', 'loaded'):
        for a in ARMS:
            path = folder/f'{a}_{key}.npz'
            if path.exists():
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    digest.update(d.get('setup_sha256', '').encode())
    for values in (nodes[:frames], tcp[:frames]):
        digest.update(values.tobytes())
    return dict(steps=frames, sha256=digest.hexdigest())


def preload_stop(folder, d, result, nodes, tcp, u, v):
    """Audit a rejected preload. Never assign an undelivered perturbation a recovery."""
    require(not d['moves'] and not d['events'] and not d['decisions'] and not d['tissue']['cut_events']
            and not d['tissue']['cut'] and not d['tissue']['seam_releases']
            and read(folder/'uncut.json') == read(folder/'final.json'), 'motion or damage before preload')
    error = d['error']
    result.update(rejection=error, failed_gate='preload')
    if error == 'repeat probe transfer failed':
        require(len(d['tracking']) == len(nodes) == 2 and not result['setup']['accepted']
                and len(result['setup']['probes']) == 2, 'unexplained probe rejection')
        result['failed_gate'] = 'probe'
        return
    require(result['setup']['accepted'] and d['phase'] == 'preload', 'unexplained setup rejection')
    result['failed_gate'] = grid.check_refusal(folder, d, result['initial'], nodes, tcp, u, v)
    if result['failed_gate'] == 'transport':
        require(len(d['tracking']) == len(nodes) == 128, 'incomplete preload')
        for j, arm in enumerate(ARMS):
            prior.check_snapshot(folder, d, 'loaded', arm, nodes[-1], tcp[-1, j], d['monitor'][-1])
    else:
        require(result['failed_gate'] == 'support', 'unexpected rejection')


def depth_trace(d, nodes, u, v):
    """Post-hoc description of deep contacts. These counts never change a verdict."""
    if not d['events']:
        return {}
    e = d['events'][0]
    arm = e['arm']
    sign = ARMS[arm]
    def sample(k):
        ids = [c['node'] for c in d['monitor'][k]['contacts'][arm]]
        xyz = nodes[k]
        depths = prior.parent.audit.edge_depths(xyz[:, 0 if sign == 1 else -1],
                                                 xyz.reshape(-1, 3)[ids], sign*u, v) if ids else []
        return dict(frame=k, contacts=ids, deep=[i for i, x in zip(ids, depths) if x >= 2.5],
                    deepest_mm=float(max(depths, default=0.)))
    indices = dict(before=e['start']-1, alarm=e['start'])
    if 'reclosed' in e:
        indices.update(reclosed=e['reclosed'], first_reload=e['reclosed']+1)
    if 'end' in e:
        indices['settled'] = e['end']
    indices.update(penultimate=len(nodes)-2, final=len(nodes)-1)
    return {name:sample(k) for name, k in indices.items() if 0 <= k < len(nodes)}


def score(folder, batch, pin):
    name = folder.name
    d = registration(folder, batch, pin)
    with np.load(folder/'support.npz', allow_pickle=False) as z:
        nodes, tcp, u, v = z['nodes'], z['tcp'], z['u'], z['v']
    require(len(nodes) == len(tcp) == len(d['monitor']) and prior.guards(d['rcm'])
            and not d['tissue']['torn'], 'missing frames, motion fault or tear')
    result = dict(name=name, control=name in batch['study']['controls'], fault=d['slot']['fault'],
                  layer_mm=d['grip']['layer_m']*1000, friction=d['grip']['friction'],
                  depth_mm=d['grip']['arms']['psm1']['depth_mm'], offset_v_mm=d['slot'].get('offset_v_mm'),
                  initial_grip=False, challenge=None, recovery=None, completed=d['passed'], phase=d['phase'],
                  physical_recovery=None, released=False,
                  closures=len(d['tissue']['cut_events']), torn=d['tissue']['torn'], monitored_steps=len(nodes),
                  prefix=prefix(folder, d, nodes, tcp), contact_depths=depth_trace(d, nodes, u, v),
                  result_sha256=sha(folder/'result.json'),
                  protocol_sha256=sha(folder/'protocol.json'), support_sha256=d['support_sha256'])
    effective = dict(d, grip=d['effective_grip'])
    if d.get('error') == 'stale target at closure':
        stop = replay.stopped(folder, batch, {'completed': False}, d, nodes, tcp, u, v)
        result.update({k: stop[k] for k in ('initial_grip', 'initial', 'setup', 'challenge', 'recovery',
                                           'history', 'rows', 'rejection')})
        result.update(failed_gate='aim', physical_recovery=stop['recovery'],
                      aim=replay.closure_checks(d['monitor'], d['tracking'], nodes, True))
        sample = d['monitor'][START]['health'][result['challenge']['arm']]
        result['challenge'].update(deepest_mm=sample['deepest_mm'], retained=len(sample['retained']))
        return result

    result['setup'] = original.verify_setup(folder, d, nodes, tcp, u, v)
    loaded, result['initial'] = grid.initial_support(folder, effective)
    if not loaded:
        require(not d['passed'], 'missing preload')
        preload_stop(folder, effective, result, nodes, tcp, u, v)
        return result

    require(result['setup']['accepted'] and np.allclose(u, d['inward'], rtol=0, atol=1e-12),
            'unauthorized advance')
    result['initial_grip'] = True
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    challenge = grid.check_challenge(effective, nodes, tcp, v)
    result['challenge'] = challenge
    if d['slot']['fault'] == 'nominal':
        require(d['passed'] and not challenge and not d['events'], 'false alarm')
    else:
        require(challenge is not None, 'missing challenge')
        sample = d['monitor'][START]['health'][challenge['arm']]
        challenge['deepest_mm'] = sample['deepest_mm']
        challenge['retained'] = len(sample['retained'])
        if not challenge['detected']:
            require(not d['passed'] and d['slot']['fault'] == 'slip' and challenge['alarm'] == 'weak'
                    and sample['deepest_mm'] < 2.5 and sample['drift_mm'] >= .15, 'unexplained alarm label')
        physical = stops.physical_pause(folder, effective, challenge, nodes, tcp, rest, u, v)
        result['physical_recovery'] = physical
        if challenge['detected']:
            result['recovery'] = grid.recovery(folder, effective, challenge, nodes, tcp, rest, u, v)
            require(result['recovery'] == physical, 'recovery replay mismatch')
        if d['phase'] != 'complete':
            require(not d['passed'], 'stopped trajectory marked complete')
            result.update(stops.partial_stop(folder, effective, nodes, tcp, u, v, centre, rest))
            return result
        require(physical and (d['passed'] == challenge['detected']), 'unqualified recovery or release')
        if not d['passed']:
            require(d['error'] == 'incorrect alarm or incomplete recovery', 'unexplained rejection')
            result.update(failed_gate='alarm_class', rejection=d['error'])
    prior.feedback(effective, centre, rest, u)
    result.update(released=True,
                  history=prior.replay(effective, nodes, tcp, u, v, centre),
                  mechanics=prior.damage(folder, effective),
                  aim=replay.closure_checks(d['monitor'], d['tracking'], nodes, False))
    return result


def compare_pairs(results):
    pairs = {}
    for r in results:
        key = (r['layer_mm'], r['friction'], r['depth_mm'])
        group = pairs.setdefault(key, {})
        direction = r['offset_v_mm']
        require(direction in (-.4, .4) and direction not in group, 'invalid or duplicate direction')
        group[direction] = r
    checks = []
    for key, signs in pairs.items():
        require(set(signs) == {-.4, .4}, 'missing paired direction')
        plus, minus = signs[.4], signs[-.4]
        delivered = bool(plus['challenge'])
        require(plus['prefix'] == minus['prefix'] and delivered == bool(minus['challenge']),
                'unmatched pre-injection history')
        if delivered:
            require(plus['prefix']['steps'] == START, 'short pre-injection trajectory')
        else:
            require(not plus['completed'] and not minus['completed'] and plus['rejection'] == minus['rejection'],
                    'different pre-injection refusals')
        checks.append(dict(layer_mm=key[0], friction=key[1], depth_mm=key[2], prefix=plus['prefix'],
                           both_applied=delivered, plus_completed=plus['completed'],
                           minus_completed=minus['completed']))
    return checks


def summarize(results, reference):
    controls = [r for r in results if r['control']]
    new = [r for r in results if not r['control']]
    require(len(controls) == 4 and len(new) == 16, 'wrong control or factorial denominator')
    for r in new:
        mismatch = r['challenge'] and not r['challenge']['detected']
        r['first_failed_gate'] = 'alarm_class' if mismatch else r.get('failed_gate')
        require(not r['recovery'] or (r['challenge'] and r['challenge']['detected'] and r['physical_recovery']),
                'strict recovery without expected detection or physical regrasp')
        require(not r['completed'] or (r['released'] and r['recovery'] and r['initial_grip']
                and not r['first_failed_gate']), 'invalid completion')
    history = {r['name']:r for r in reference['cases']}
    for row in controls:
        old = history[row['name']]
        row['replicated'] = old['completed'] and row['completed'] and row['support_sha256'] == old['support_sha256']
    reference_prefix = next(c['prefix'] for c in controls if c['name'] == 'nominal')
    require(all(c['prefix'] == reference_prefix for c in controls), 'control prefixes differ')
    pairs = compare_pairs(new)
    require(len(pairs) == 8, 'missing matched inputs')
    delivered = sum(p['both_applied'] for p in pairs)
    copied = sum(r['replicated'] for r in controls)
    counts = grid.counts(new)
    target = copied == 4 and delivered == 8 and all(
        f['successes'] == f['total'] == 16 for f in counts.values())
    by_factor = {factor: {str(level): grid.counts([r for r in new if r[factor] == level])
                          for level in sorted({r[factor] for r in new})} for factor in run.FACTORS}
    comparison = dict(target_met=target, controls_reproduced=copied, matched_pairs=len(pairs),
                      pairs_challenged=delivered, pairs_both_completed=sum(
                          p['plus_completed'] and p['minus_completed'] for p in pairs),
                      first_failures=dict(Counter(r['first_failed_gate'] for r in new if not r['completed'])),
                      failures_by_gate=dict(Counter(r['failed_gate'] for r in new if not r['completed'])))
    applied = [r for r in new if r['challenge']]
    physical = dict(released=grid.fraction(sum(r['released'] for r in new), len(new)),
                    recovered=grid.fraction(sum(bool(r['physical_recovery']) for r in applied), len(applied)),
                    alarms=dict(Counter(r['challenge']['alarm'] for r in applied)))
    return dict(counts=counts, physical=physical, controls=grid.counts(controls), comparison=comparison, pairs=pairs,
                by_factor=by_factor, cases=results)


def verify(root):
    batch = read(root/'registration.json')
    pin = sha(root/'registration.json')
    require(batch == run.manifest(), 'registration, policy or source drift')
    grid.check_sources(batch['parent']['parent']['previous'])
    reference = read(run.PARENT)
    require(reference['verifier_sha256'] == sha(Path(__file__).with_name('verify_bilateral_adaptive_v3.py'))
            and reference['parent_verifier_sha256'] == sha(Path(replay.__file__)), 'prior verifier drift')
    names = batch['cases']
    outcomes = read(root/'outcomes.json')
    require(set(outcomes) == set(names) == {p.name for p in root.iterdir() if p.is_dir()}
            and all(read(root/n/'result.json')['outcome'] == outcomes[n] for n in names), 'incomplete grid')
    results = [score(root/name, batch, pin) for name in names]
    return dict(id=batch['study']['id'], evidence_verified=True, batch_sha256=pin,
                parent_summary_sha256=sha(run.PARENT), verifier_sha256=sha(Path(__file__)),
                stop_verifier_sha256=sha(Path(stops.__file__)),
                **summarize(results, reference))


def flat_row(row):
    fields = ('name', 'control', 'layer_mm', 'friction', 'depth_mm', 'offset_v_mm', 'initial_grip',
              'completed', 'released', 'phase', 'first_failed_gate', 'failed_gate', 'rejection', 'closures',
              'torn', 'replicated')
    out = {k:row.get(k) for k in fields}
    out['setup_steps'] = row['setup']['extra_steps']
    out['probes'] = len(row['setup']['probes'])
    for a in ARMS:
        out[a+'_entry_mm'] = row['setup']['entry_mm'][a]
        out[a+'_depth_command_mm'] = row['setup']['settings'][a]['depth_mm']
        out[a+'_close_rad'] = row['setup']['settings'][a]['close_rad']
        for key in ('deepest_mm', 'persistent', 'transport_mm'):
            out[a+'_'+key] = row['initial'].get(a, {}).get(key)
    for section, keys in [('challenge', ('arm', 'alarm', 'drift_mm', 'deepest_mm', 'retained', 'detected')),
                          ('physical_recovery', ('retained', 'transport_mm')),
                          ('recovery', ('steps', 'pull_mm', 'transport_mm', 'retained', 'deepest_mm'))]:
        for key in keys:
            out[section+'_'+key] = (row[section] or {}).get(key)
    out['max_aim_drift_mm'] = max((s['drift_mm'] for s in row.get('aim', [])), default=None)
    out['stop_depth_mm'] = row.get('stop', {}).get('depth_mm')
    for stage in ('before', 'alarm', 'reclosed', 'first_reload', 'settled', 'final'):
        sample = row['contact_depths'].get(stage)
        out[stage+'_deep_count'] = len(sample['deep']) if sample else None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, help='new summary file')
    parser.add_argument('--csv', type=Path, help='new per-slot CSV')
    args = parser.parse_args()
    summary = verify(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run.base.write(args.out, summary)
    if args.csv:
        rows = [flat_row(r) for r in summary['cases']]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(summary['comparison'])
    print(summary['counts'])


if __name__ == '__main__':
    main()
