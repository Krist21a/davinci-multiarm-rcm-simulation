"""Audit paired Phase 2.3 runs, including every strain and correction decision."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import verify_bilateral_cut_v1 as parent
from verify_bilateral_cut_v1 import ROOT, read, require, sha
from bilateral_tension_policy import decision

SPEC = ROOT/'config/task/bilateral_tension_v1.json'
PARENT = ROOT/'validation/task/bilateral_cut_v1/summary.json'
TARGETS = [3, 5, 7, 9]
ARMS = {'psm1': 1, 'psm3': -1}


def recompute(centre, rest, closures, row):
    """Recover the original median and an invariant material edge from raw XYZ."""
    require(centre.shape == (442, 14, 2, 3) and rest.shape == (14,), 'centre array shape')
    require(np.isfinite(centre).all() and np.isfinite(rest).all() and np.all(rest > 0), 'invalid rest or centre')
    extension = np.linalg.norm(centre[:, :, 1]-centre[:, :, 0], axis=2)/rest - 1
    start = np.array([0, *TARGETS])[closures]+2
    signal = np.array([np.median(values[i:13]) for values, i in zip(extension, start)])
    return signal, extension[:, row]


def check_motion(record, origins, u):
    changed = record['delta_mm'] != 0
    require(record['accepted'] == (list(ARMS) if changed else []), 'missing or partial pair')
    require(set(record['commands']) == (set(ARMS) if changed else set()), 'unexpected motion command')
    for arm, sign in ARMS.items():
        for side in ('before', 'after'):
            target = origins[arm]-sign*u*record[side+'_mm']*.001
            measured = record['tcp_'+side][arm]
            require(np.linalg.norm(target-measured) <= .00001, 'missed tool target')
        if changed:
            q = np.asarray(record['commands'][arm])
            require(q.shape == (6,) and np.isfinite(q).all(), 'invalid joint solution')
            diff = np.subtract(record['tcp_after'][arm], record['tcp_before'][arm])
            require(np.linalg.norm(diff*1000+sign*u*record['delta_mm']) < .005, 'asymmetric motion')


def audit(folder, mode):
    mechanics = parent.verify(folder)
    data, registration = read(folder/'result.json'), read(folder/'protocol.json')
    spec = read(SPEC)
    require(data['mode'] == registration['mode'] == mode, 'wrong comparison mode')
    require(data['control'] == registration['control'] == spec, 'changed feedback settings')
    require(data['controller_sha256'] == read(PARENT)['controller_sha256'], 'changed simulator physics')
    require(data['hashes'][SPEC.name] == sha(SPEC) and data['hashes'][PARENT.name] == sha(PARENT),
            'registration drift')
    require(all(data['hashes'][name] == pin for name, pin in read(PARENT)['sources'].items()),
            'different Phase 2.2 source')
    for filename in ('run_bilateral_tension_v1.py', 'bilateral_tension_policy.py'):
        require(data['hashes'][filename] == sha(ROOT/'scripts/task'/filename), 'changed source: '+filename)
    frames = data['tracking']
    snapshots = folder/'centre.npz'
    require(sha(snapshots) == data['centre_sha256'], 'centre evidence changed')
    closures = np.array([f['closures'] for f in frames])
    with np.load(snapshots, allow_pickle=False) as archive:
        centre, rest = archive['centre'], archive['rest']
    signal, fixed = recompute(centre, rest, closures, spec['sentinel_row'])
    for key, values in [('strain', signal), ('fixed_strain', fixed)]:
        require(np.allclose(values, [f[key] for f in frames], atol=1e-10, rtol=0), 'strain mismatch: '+key)
    with np.load(folder/'psm1_loaded.npz', allow_pickle=False) as loaded:
        u = loaded['u']
        require(np.allclose(u, data['inward'], atol=1e-12, rtol=0), 'wrong lateral axis')
    # Positions and raw strain at each significant checkpoint independently
    # match the sidecar used by the original world-mesh verification.
    for name, end in zip(parent.PHASES[1:], (128, 184, 255, 326, 397, 442)):
        for arm in ARMS:
            with np.load(folder/f'{arm}_{name}.npz', allow_pickle=False) as state:
                xyz = state['nodes'].reshape(14, 24, 3)[:, 11:13]
                require(np.array_equal(xyz, centre[end-1]), 'centre snapshot mismatch: '+name)
                wanted = np.array(data['origins'][arm])-ARMS[arm]*u*frames[end-1]['pull_mm']*.001
                require(np.linalg.norm(wanted-state['tcp'][:, 3]) < .00001, 'tool checkpoint mismatch')
    decisions = data['decisions']
    require(len(decisions) == 20, 'missing decision')
    pull, cursor = .2, 0
    settled = []
    for step, frame in enumerate(frames, 1):
        require(abs(pull-frame['pull_mm']) < 1e-10, 'stale pull command')
        # Review starts after the eight post-closure steps. The first 15
        # steps are at the intermediate waypoint and must never move a grasper.
        for closure, start in enumerate((184, 255, 326, 397), 1):
            tick = step-start
            if not 1 <= tick <= 30:
                continue
            require(frame['phase'] == 'review_'+str(TARGETS[closure-1]) and frame['tick'] == tick,
                    'out-of-window review')
            if tick == 30:
                settled.append(step-1)
            if tick in spec['review_ticks']:
                record = decisions[cursor]
                require((record['step'], record['tick'], record['closures']) == (step, tick, closure),
                        'wrong control timing')
                expected = decision(spec, mode, pull, frame['strain'])
                require(all(record[k] == value for k, value in expected.items()), 'control replay mismatch')
                check_motion(record, data['origins'], u)
                pull = record['after_mm']
                cursor += 1
    require(cursor == 20 and len(settled) == 4, 'incomplete observation schedule')
    active = closures > 0
    errors = np.abs(signal-spec['target'])
    indices = np.array(settled)
    metrics = dict(mechanics=mechanics, centre_sha256=sha(snapshots),
                   strain_at_review=signal[indices].tolist(), pull_at_review_mm=[frames[i]['pull_mm'] for i in settled],
                   fixed_row_at_review=fixed[indices].tolist(), settled_mae=float(errors[indices].mean()),
                   post_cut_mae=float(errors[active].mean()), peak_strain=float(signal[active].max()),
                   ready_strain=float(signal[-1]), ready_error=float(signal[-1]-spec['target']),
                   ready_fixed_strain=float(fixed[-1]), paired_moves=sum(d['delta_mm'] != 0 for d in decisions),
                   bound_hits=sum(d['saturated'] for d in decisions) if mode == 'feedback' else 0,
                   final_pull_mm=pull)
    return metrics, data, centre


def compare(fixed, feedback, spec):
    require(fixed['settled_mae'] > 0 and fixed['post_cut_mae'] > 0
            and fixed['paired_moves'] == 0, 'invalid fixed control')
    reduction = 1-feedback['settled_mae']/fixed['settled_mae']
    gates = dict(feedback_active=feedback['paired_moves'] > 0, settled_mae=reduction >= spec['min_mae_reduction'],
                 post_cut_mae=feedback['post_cut_mae'] < fixed['post_cut_mae'],
                 fixed_bond=feedback['ready_fixed_strain'] < fixed['ready_fixed_strain'])
    return dict(passed=all(gates.values()), gates=gates, settled_mae_reduction=reduction,
                post_cut_mae_reduction=1-feedback['post_cut_mae']/fixed['post_cut_mae'],
                fixed=fixed, feedback=feedback)


def commanded_pull(frame):
    # pull_mm is the controller setpoint. Phase 2.2 loads it in four equal
    # increments, two simulation samples per increment, before holding.
    if frame['phase'] == 'preload':
        return frame['pull_mm']*min(4, (frame['tick']+1)//2)/4
    return frame['pull_mm']


def write_trace(path, fixed, feedback):
    with path.open('x', encoding='utf8', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['step', 'simulation_s', 'phase', 'closures', 'fixed_strain', 'feedback_strain',
                         'fixed_row9', 'feedback_row9', 'fixed_pull_mm', 'feedback_pull_mm'])
        for i, (a, b) in enumerate(zip(fixed['tracking'], feedback['tracking'], strict=True), 1):
            writer.writerow([i, a['time_s'], a['phase'], a['closures'], a['strain'], b['strain'],
                             a['fixed_strain'], b['fixed_strain'], commanded_pull(a), commanded_pull(b)])


def verify(fixed_folder, feedback_folder, trace=None):
    fixed, a, centre_a = audit(fixed_folder, 'fixed')
    feedback, b, centre_b = audit(feedback_folder, 'feedback')
    require(a['hashes'] == b['hashes'] and a['protocol'] == b['protocol'] and a['grip'] == b['grip'],
            'unmatched sources or protocol')
    require([(f['phase'], f['time_s'], f['closures']) for f in a['tracking']] ==
            [(f['phase'], f['time_s'], f['closures']) for f in b['tracking']], 'unmatched sample times')
    first = next((r['step'] for r in b['decisions'] if r['delta_mm'] != 0), len(a['tracking']))
    require(np.array_equal(centre_a[:first], centre_b[:first]), 'trajectories differ before first correction')
    for name in ('uncut', 'edges_3', 'edges_5', 'edges_7', 'edges_9', 'final'):
        require(read(fixed_folder/(name+'.json')) == read(feedback_folder/(name+'.json')), 'different damage')
    result = compare(fixed, feedback, a['control'])
    result.update(matched_until_step=first, protocol=a['control'], verifier_sha256=sha(Path(__file__)))
    if trace is not None:
        write_trace(trace, a, b)
        result['trace_sha256'] = sha(trace)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixed', type=Path)
    parser.add_argument('feedback', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--trace', type=Path, help='Write verified per-step comparison to a fresh CSV')
    args = parser.parse_args()
    result = verify(args.fixed, args.feedback, args.trace)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open('x', encoding='utf8', newline='\n') as output:
            output.write(text+'\n')
    print(text)
    raise SystemExit(0 if result['passed'] else 1)
