"""Independent replay of contact setup, corrected motions and the full cutting task."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np

import verify_bilateral_robustness_v1 as grid
from verify_bilateral_robustness_v1 import ARMS, prior, read, require, sha
import run_bilateral_adaptive_v1 as runner
import run_bilateral_adaptive_v2 as coordinated
from bilateral_adaptive_trial import policy


def relative_mesh(folder, arm, stage):
    with np.load(folder/f'{arm}_{stage}.npz', allow_pickle=False) as file:
        tcp = file['tcp']
        return [(file[face]-tcp[:, 3])@tcp[:, :3] for face in runner.live.grip.FACES]


def verify_angle(original, actual, reduction):
    """Recover each jaw rotation from the world mesh in the wrist frame."""
    for sign, x, y in zip((-1, 1), original, actual, strict=True):
        a, b = x-x.mean(0), y-y.mean(0)
        left, _, right = np.linalg.svd(a.T@b)
        rotation = left@right
        angle = np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1))
        require(np.linalg.det(rotation) > 0 and np.max(np.abs(a@rotation-b)) < 1e-8
                and abs(angle-reduction) < 1e-6, 'jaw rotation not reproduced')
        if reduction > 0:
            require(sign*(y-x).mean(0)[1] > 0, 'jaw rotated outwards')


def confirm_hold(record, q):
    require(np.allclose(record['q'], q, rtol=0, atol=1e-6)
            and np.allclose(record['blade'], 0., rtol=0, atol=1e-6)
            and record['unchanged'] and prior.guards(record['rcm'])
            and .04 <= record['strain'] <= .25, 'unprotected setup motion')


def verify_probe(d, stage, mesh, frames, xyz, tcp, u, v):
    """Recompute the first two steps in the same material frame as the closure."""
    start = d['checkpoints'][stage]
    cfg = d['adaptation']
    moved = {}
    for j, (a, sign) in enumerate(ARMS.items()):
        ref = prior.monitor.reference(start['contacts'][a])
        common = set(ref)
        before, origin = mesh[a]
        for k in range(2):
            frame = frames[k]
            require(abs(frame['time_s']-start['t']-(k+1)*.05) < 1e-8
                    and frame['stage'] == 'active' and frame['closures'] == 0
                    and frame['step_before'] == k, 'discontinuous probe')
            h = prior.monitor.measure(xyz[k], tcp[k, j], frame['contacts'][a], ref, common,
                                      sign*u, v, 0 if sign == 1 else -1, d['grip']['layer_m'], 3, 2.5, .15)
            require(h == frame['health'][a] and h['state'] == 'stable', 'weak or invalid probe')
            common.intersection_update(h['retained'])
            delta = tcp[k, j, :, 3]-origin
            require(np.linalg.norm(delta+.001*cfg['probe_mm']*sign*u) < 1e-5, 'probe command mismatch')
        ids = sorted(common)
        shifted = xyz[1].reshape(-1, 3)[ids]-before[ids]
        moved[a] = float(np.median(shifted@(-sign*u))*1000)
    return moved


def verify_adjustment(d, action, stage, changed, current, mesh, steps, xyz, tools, u, v, control):
    kind, a, start, end = (action[k] for k in ('kind', 'arm', 'start', 'end'))
    sequence = (['unload']*2 if kind == 'probe' else [])+['open']*2
    sequence += (['advance']*4 if kind == 'depth' else [])+['close']*8
    require([f['stage'] for f in steps[start:end]] == sequence, 'correction sequence')
    other = next(arm for arm in ARMS if arm != a)
    j = list(ARMS).index(a)
    ref = prior.monitor.reference(d['checkpoints'][stage]['contacts'][other])
    common = set(ref)
    if kind == 'probe':
        for frame in d['setup']['rejected_probe']['monitor']:
            common.intersection_update(frame['health'][other]['retained'])
    open_angle = current['open_rad']
    angles = [current['arms'][a]['close_rad']]*2 if kind == 'probe' else []
    angles += [open_angle]*(len(sequence)-8-len(angles))
    angles += list(np.repeat([.035, .020, .016, changed['arms'][a]['close_rad']], 2))
    for k in range(start, end):
        frame = steps[k]
        confirm_hold(frame, control)
        require(frame['arm'] == a, 'wrong arm moved')
        holder = current if frame['stage'] == 'unload' else changed
        for arm, angle in ((a, angles[k-start]), (other, holder['arms'][other]['close_rad'])):
            require(len(frame['angles'][arm]) == 2 and np.allclose(frame['angles'][arm], angle, atol=1e-6,
                    rtol=0), 'incorrect correction angle')
        if frame['stage'] in ('open', 'advance'):
            require(not frame['contacts'][a], 'grasped during reposition')
        sign = ARMS[other]
        h = prior.monitor.measure(xyz[k], tools[k, 1-j], frame['contacts'][other], ref, common, sign*u, v,
                                  0 if sign == 1 else -1, current['layer_m'], 3, 2.5, .15)
        require(h['state'] == 'stable', 'opposite side lost')
        common.intersection_update(h['retained'])
        require(np.linalg.norm(tools[k, 1-j, :, 3]-mesh[other][1]) < 1e-5, 'anchoring pose changed')
        progress = min(1., (k-start)//2/2) if kind == 'depth' else 0.
        delta = tools[k, j, :, 3]-mesh[a][1]
        expected = .001*progress*(action['target']-action['previous'])*ARMS[a]*u
        require(np.linalg.norm(delta-expected) < 1e-5, 'entry displacement')


def verify_setup(folder, d, nodes, tcp, u, v):
    cfg, setup = d['adaptation'], d['setup']
    steps = setup['steps']
    if steps:
        require(sha(folder/'setup.npz') == d['setup_sha256'], 'changed extra steps')
        with np.load(folder/'setup.npz', allow_pickle=False) as z:
            extra, extra_tcp = z['nodes'], z['tcp']
            require(len(steps) == len(extra) == len(extra_tcp) and np.array_equal(z['u'], u)
                    and np.array_equal(z['v'], v), 'adjustment evidence axes or timing')
    entry = d['checkpoints']['entry']
    ready = read(runner.ROOT/'config/task/m5_v3_frozen_fixture_v1.json')['ready_q']
    confirm_hold(entry, ready)
    require(all(abs(s['t']-entry['t']-.05*(k+1)) < 1e-8 for k, s in enumerate(steps)), 'unobserved setup')
    original = d['grip']
    current = deepcopy(original)
    for arm, p in current['arms'].items():
        p['close_rad'] = policy.thickness_angle(cfg, p['close_rad'], current['layer_m'])
    nominal = folder.parent/'nominal'
    initial_angles = {a: relative_mesh(nominal, a, 'entry') for a in ARMS}

    def snapshot(stage):
        mesh, depth = {}, {}
        for a in ARMS:
            info, points, _ = grid.snapshot(folder, d, stage, a)
            require(info['count'] >= 3, 'insufficient opposed support')
            depth[a] = info['deepest_mm']
            with np.load(folder/f'{a}_{stage}.npz', allow_pickle=False) as s:
                mesh[a] = points, s['tcp'][:, 3]
            angle = original['arms'][a]['close_rad']-current['arms'][a]['close_rad']
            verify_angle(initial_angles[a], relative_mesh(folder, a, stage), angle)
        return mesh, depth

    mesh, depths = snapshot('entry')
    cursor = index = 0

    def correction(kind, a, stage, mesh):
        nonlocal cursor, index, current
        event = setup['actions'][index]
        parameter = 'depth_mm' if kind == 'depth' else 'close_rad'
        prev = current['arms'][a][parameter]
        target = policy.correction(cfg, kind, prev)
        require(event == dict(kind=kind, arm=a, previous=prev, target=target, start=cursor,
                              end=cursor+(14 if kind == 'depth' else 12)), 'wrong setup action')
        changed = deepcopy(current)
        changed['arms'][a][parameter] = target
        if kind == 'probe' and 'coordination' in cfg:
            other = next(arm for arm in ARMS if arm != a)
            angle = current['arms'][other]['close_rad']
            next_angle = coordinated.supporting_angle(cfg, angle, moved[other])
            require(setup['support'] == dict(arm=other, previous=angle, target=next_angle,
                                            step=cursor+2), 'support correction mismatch')
            changed['arms'][other]['close_rad'] = next_angle
        verify_adjustment(d, event, stage, changed, current, mesh, steps, extra, extra_tcp, u, v, ready)
        current = changed
        cursor = event['end']
        index += 1

    shallow = policy.deficient(depths, 2.5)
    if shallow:
        correction('depth', shallow, 'entry', mesh)
    probes = setup['probes']
    require(1 <= len(probes) <= 2, 'invalid probe count')
    missed = None
    for i, item in enumerate(probes):
        stage = f'candidate_{i}'
        candidate = d['checkpoints'][stage]
        require(abs(candidate['t']-entry['t']-cursor*.05) < 1e-8, 'unobserved reclosure')
        mesh, depth = snapshot(stage)
        require(min(depth.values()) >= 2.5, 'shallow grip before first pull')
        if cursor:
            for j, a in enumerate(ARMS):
                require(np.array_equal(extra[cursor-1].reshape(-1, 3), mesh[a][0])
                        and np.array_equal(extra_tcp[cursor-1, j, :, 3], mesh[a][1]),
                        'reclosure snapshot mismatch')
        else:
            require(candidate['contacts'] == entry['contacts'], 'entry mismatch')
        if i+1 < len(probes):
            records = setup['rejected_probe']['monitor']
            require(len(records) == 2 and all(s['stage'] == 'probe' for s in steps[cursor:cursor+2]),
                    'missing rejected trial')
            moved = verify_probe(d, stage, mesh, records, extra[cursor:], extra_tcp[cursor:], u, v)
            cursor += 2
        else:
            moved = verify_probe(d, stage, mesh, d['monitor'], nodes, tcp, u, v)
        missed = policy.deficient(moved, cfg['probe_mm']*.8)
        require(item['name'] == stage and item['deficient'] == missed
                and all(abs(item['moved_mm'][a]-moved[a]) < 1e-9 for a in ARMS), 'wrong probe decision')
        if i+1 < len(probes):
            require(missed is not None, 'unnecessary regrasp')
            correction('probe', missed, stage, mesh)
    require(cursor == len(steps) and index == len(setup['actions']) and d['effective_grip'] == current,
            'unknown steps or changes')
    if not missed:
        require(d['checkpoints']['closed'] == candidate and all(
                sha(folder/f'{a}_closed.npz') == sha(folder/f'{a}_{stage}.npz') for a in ARMS),
                'wrong candidate promoted')
    require(('support' in setup) == ('coordination' in cfg and len(probes) == 2), 'extra support action')
    return dict(entry_mm=depths, accepted=not missed, last_deficient=missed, probes=probes,
                support_adjustment=setup.get('support'),
                settings=current['arms'], actions=setup['actions'], extra_steps=cursor)


def score(folder, batch, old):
    name = folder.name
    screen = batch['previous']['screen']
    batch_sha = sha(folder.parent/'registration.json')
    d = grid.verify_registration(folder, name, screen, batch_sha)
    initial = read(folder/'protocol.json')
    require(d['adaptation'] == initial['adaptation'] == batch['adaptation']
            and initial['setup'] == dict(steps=[], probes=[], actions=[]), 'policy registration drift')
    with np.load(folder/'support.npz', allow_pickle=False) as s:
        nodes, tcp, u, v = s['nodes'], s['tcp'], s['u'], s['v']
    setup = verify_setup(folder, d, nodes, tcp, u, v)
    result = dict(name=name, fault=d['slot']['fault'], setup=setup, previous_completed=old['completed'],
                  completed=d['passed'], initial_grip=False, challenge=None, recovery=None,
                  replicated=d['support_sha256'] == old.get('support_sha256'), monitored_steps=len(nodes),
                  result_sha256=sha(folder/'result.json'), support_sha256=d['support_sha256'],
                  closures=len(d['tissue']['cut_events']), torn=d['tissue']['torn'])
    require(prior.guards(d['rcm']) and not result['torn'], 'motion fault or torn sheet')
    if not d['passed']:
        require(not setup['accepted'] and d['error'] == 'repeat probe transfer failed' and not d['moves']
                and not d['events'] and len(d['tracking']) == len(nodes) == 2 and not result['closures']
                and read(folder/'final.json') == read(folder/'uncut.json'), 'unexplained refusal')
        result['rejection'] = d['error']
        return result
    require(setup['accepted'] and d['phase'] == 'complete' and 'error' not in d, 'unauthorized progress')
    effective = dict(d, grip=d['effective_grip'])
    loaded, support = grid.initial_support(folder, effective)
    require(loaded, 'missing full preload')
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    challenge = grid.check_challenge(effective, nodes, tcp, v)
    restored = grid.recovery(folder, effective, challenge, nodes, tcp, rest, u, v)
    require((result['fault'] == 'nominal' and not d['events']) or
            (result['fault'] != 'nominal' and challenge and challenge['detected'] and restored), 'missed challenge')
    prior.feedback(effective, centre, rest, u)
    result.update(initial_grip=True, initial=support, challenge=challenge, recovery=restored,
                  history=prior.replay(effective, nodes, tcp, u, v, centre), mechanics=prior.damage(folder, effective))
    return result


def compare(rows):
    old = [r for r in rows if r['previous_completed']]
    failed = [r for r in rows if not r['previous_completed']]
    return dict(retained=sum(r['completed'] for r in old), identical=sum(r['replicated'] for r in old),
                converted=sum(r['completed'] for r in failed),
                target_met=len(old) == 9 and len(failed) == 3 and all(r['completed'] for r in rows)
                and all(r['replicated'] for r in old))


def verify(root, first=None):
    batch = read(root/'registration.json')
    second = 'coordination' in batch['adaptation']
    require(second == (first is not None), 'use --first for the coordinated screen only')
    require(batch == (coordinated if second else runner).manifest(), 'batch drift')
    grid.check_sources(batch['previous'])
    previous = read(runner.PARENT)
    require(previous['verifier_sha256'] == sha(Path(grid.__file__)), 'prior verifier drift')
    cases = batch['previous']['screen']['cases']
    outcomes = read(root/'outcomes.json')
    require(set(cases) == set(outcomes) == {p.name for p in root.iterdir() if p.is_dir()}
            and all(read(root/n/'result.json')['outcome'] == outcomes[n] for n in cases), 'incomplete grid')
    old = {r['name']:r for r in previous['cases']}
    results = [score(root/name, batch, old[name]) for name in cases]
    comparison = compare(results)
    if second:
        earlier = verify(first)
        before = {row['name']:row for row in earlier['cases']}
        original = [r for r in results if before[r['name']]['completed']]
        identical = sum(r['support_sha256'] == before[r['name']]['support_sha256'] for r in original)
        comparison.update(first_batch_sha256=earlier['batch_sha256'], first_completed=len(original),
                          identical_to_first=identical, first_counts=earlier['counts'])
        comparison['target_met'] &= identical == len(original)
    return dict(id=(batch['adaptation'].get('coordination') or batch['adaptation'])['id'],
                evidence_verified=True, comparison=comparison,
                counts=grid.counts(results), batch_sha256=sha(root/'registration.json'),
                verifier_sha256=sha(Path(__file__)), cases=results)


def flat_row(row):
    setup = row['setup']
    item = dict(name=row['name'], previous_completed=row['previous_completed'], completed=row['completed'],
                replicated=row['replicated'], setup_steps=setup['extra_steps'], probes=len(setup['probes']),
                rejection=row.get('rejection'), closures=row['closures'], tears=row['torn'])
    for arm in ARMS:
        item[arm+'_entry_mm'] = setup['entry_mm'][arm]
        item[arm+'_depth_command_mm'] = setup['settings'][arm]['depth_mm']
        item[arm+'_final_rad'] = setup['settings'][arm]['close_rad']
        item[arm+'_first_probe_mm'] = setup['probes'][0]['moved_mm'][arm]
        item[arm+'_last_probe_mm'] = setup['probes'][-1]['moved_mm'][arm]
        for k in ('deepest_mm', 'transport_mm', 'persistent'):
            item[arm+'_'+k] = row.get('initial', {}).get(arm, {}).get(k)
    item['challenge'] = (row['challenge'] or {}).get('alarm')
    item['restored_mm'] = (row['recovery'] or {}).get('transport_mm')
    return item


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--first', type=Path, help='first raw screen for v2 paired replay')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    summary = verify(args.root, args.first)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write('\n')
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        rows = [flat_row(r) for r in summary['cases']]
        with args.csv.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(summary['comparison'])
    print(summary['counts'])
