"""Replay the separate G transfer pair, conditional on reproducing two controls."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

import verify_bilateral_reseat_v1 as audit
from verify_bilateral_reseat_v1 import (ARMS, START, grid, initial, mp, old, original, parent,
                                        prior, read, require, sha, stops)
import run_bilateral_reseat_transfer_v1 as run

MAIN = run.main.ROOT/'validation/task/bilateral_reseat_v1/summary.json'


def combined_setup(folder, d, nodes, tcp, u, v):
    """Independently check the G sequence: PSM1 reposition, failed probe, PSM3 adjustment."""
    setup, cfg = d['setup'], d['adaptation']
    stages = ['entry', 'candidate_0', 'candidate_1']
    seen = [audit.observed(folder, d, s, u, v) for s in stages]
    require(seen == setup['deep_observations'] and len(seen[0]['ids']['psm1']) == 1
            and len(seen[0]['ids']['psm3']) >= 2 and all(len(x) >= 2 for row in seen[1:]
            for x in row['ids'].values()), 'incorrect deep gates')
    grip = deepcopy(d['grip'])
    for arm in ARMS:
        p = grip['arms'][arm]
        p['close_rad'] = original.policy.thickness_angle(cfg, p['close_rad'], grip['layer_m'])
    p = grip['arms']['psm1']
    delta = (3.2-p['depth_mm'])*u+(1.4-p['shift_mm'])*v
    ids = audit.project(folder/'psm1_entry.npz', delta, grip['layer_m'])
    require(len(ids) >= 2 and 0 < np.linalg.norm(delta) <= .7 and setup['reseat'] ==
            dict(depth_mm=3.2, shift_mm=1.4, projected_ids=ids, delta_mm=delta.tolist()), 'projection')
    first = dict(kind='reseat', arm='psm1', start=0, end=14, previous=p['depth_mm'], target=3.2,
                 previous_shift=p['shift_mm'], target_shift=1.4)
    p.update(depth_mm=3.2, shift_mm=1.4)
    entry = d['checkpoints']['entry']
    ready = read(run.main.ROOT/'config/task/m5_v3_frozen_fixture_v1.json')['ready_q']
    original.confirm_hold(entry, ready)
    steps = setup['steps']
    with np.load(folder/'setup.npz', allow_pickle=False) as z:
        xyz, poses = z['nodes'], z['tcp']
        require(np.array_equal(z['u'], u) and np.array_equal(z['v'], v) and len(xyz) == len(poses) == 28,
                'missing combined correction frames')
    require(len(steps) == 28 and all(abs(s['t']-entry['t']-.05*(k+1)) < 1e-8 for k, s in enumerate(steps))
            and [s['stage'] for s in steps[:16]] == ['open']*2+['advance']*4+['close']*8+['probe']*2,
            'unobserved correction steps')

    def snapshot(stage, settings):
        mesh = {}
        for arm in ARMS:
            reduction = d['grip']['arms'][arm]['close_rad']-settings['arms'][arm]['close_rad']
            original.verify_angle(original.relative_mesh(folder.parent/'nominal', arm, 'entry'),
                                  original.relative_mesh(folder, arm, stage), reduction)
            with np.load(folder/f'{arm}_{stage}.npz', allow_pickle=False) as z:
                mesh[arm] = z['nodes'], z['tcp'][:, 3]
                if stage != 'entry':
                    k = 13 if stage == 'candidate_0' else 27
                    require(np.array_equal(xyz[k].reshape(-1, 3), z['nodes'])
                            and np.array_equal(poses[k, list(ARMS).index(arm)], z['tcp'])
                            and steps[k]['contacts'] == d['checkpoints'][stage]['contacts']
                            and steps[k]['t'] == d['checkpoints'][stage]['t'], 'candidate evidence')
        return mesh

    start = snapshot('entry', grip)
    reference = prior.monitor.reference(entry['contacts']['psm3'])
    common = set(reference)
    angles = [grip['open_rad']]*6+list(np.repeat([.035, .020, .016, p['close_rad']], 2))
    for k, s in enumerate(steps[:14]):
        original.confirm_hold(s, ready)
        require(s['arm'] == 'psm1' and (k >= 6 or not s['contacts']['psm1']), 'loaded reposition')
        for arm, angle in [('psm1', angles[k]), ('psm3', grip['arms']['psm3']['close_rad'])]:
            require(len(s['angles'][arm]) == 2 and np.allclose(s['angles'][arm], angle, atol=1e-6, rtol=0),
                    'incorrect aperture')
        move = min(k//2, 2)*.0005*delta
        require(np.linalg.norm(poses[k, 0, :, 3]-start['psm1'][1]-move) < 1e-5
                and np.linalg.norm(poses[k, 1, :, 3]-start['psm3'][1]) < 1e-5, 'incorrect correction')
        h = prior.monitor.measure(xyz[k], poses[k, 1], s['contacts']['psm3'], reference, common,
                                  -u, v, -1, grip['layer_m'], 3, 2.5, .15)
        require(h['state'] == 'stable', 'lost support during correction')
        common.intersection_update(h['retained'])
    before = snapshot('candidate_0', grip)
    rejected = setup['rejected_probe']['monitor']
    moved = original.verify_probe(d, 'candidate_0', before, rejected, xyz[14:16], poses[14:16], u, v)
    require(moved['psm3'] < .04 <= moved['psm1'], 'wrong transfer refusal')
    modified = deepcopy(grip)
    angle = grip['arms']['psm3']['close_rad']
    next_angle = original.policy.correction(cfg, 'probe', angle)
    other = original.coordinated.supporting_angle(cfg, p['close_rad'], moved['psm1'])
    modified['arms']['psm3']['close_rad'] = next_angle
    modified['arms']['psm1']['close_rad'] = other
    second = dict(kind='probe', arm='psm3', previous=angle, target=next_angle, start=16, end=28)
    require(setup['actions'] == [first, second] and d['effective_grip'] == modified
            and setup['support'] == dict(arm='psm1', previous=p['close_rad'], target=other, step=18),
            'incorrect probe adjustment')
    original.verify_adjustment(d, second, 'candidate_0', modified, grip, before, steps, xyz, poses, u, v, ready)
    after = snapshot('candidate_1', modified)
    passed = original.verify_probe(d, 'candidate_1', after, d['monitor'], nodes, tcp, u, v)
    require(min(passed.values()) >= .04 and len(setup['probes']) == 2
            and d['checkpoints']['closed'] == d['checkpoints']['candidate_1'] and all(
                sha(folder/f'{a}_closed.npz') == sha(folder/f'{a}_candidate_1.npz') for a in ARMS),
            'unverified probe after adjustment')
    for i, values in enumerate([moved, passed]):
        probe = setup['probes'][i]
        require(probe['name'] == stages[i+1] and probe['deficient'] == ('psm3' if not i else None)
                and all(abs(probe['moved_mm'][a]-values[a]) < 1e-9 for a in ARMS), 'probe measurements')
    return dict(accepted=True, reseated=True, actions=setup['actions'], extra_steps=28, settings=modified['arms'],
                deep_observations=seen, travel_mm=float(np.linalg.norm(delta)), projected_ids=ids,
                probes=setup['probes'], support_adjustment=setup['support'])


def score_transfer(folder, batch, pin):
    d = initial.registration(folder, batch, pin)
    audit.check_offset(d)
    nodes, tcp, u, v = initial.entry(folder, d)
    setup = combined_setup(folder, d, nodes, tcp, u, v)
    prefix = old.prefix(folder, d, nodes, tcp)
    loaded, support = grid.initial_support(folder, dict(d, grip=d['effective_grip']))
    require(loaded and prefix['steps'] == START and np.allclose(u, d['inward'], rtol=0, atol=1e-12),
            'missing accepted preload')
    pre = initial.initial_window(folder, d, nodes, tcp, u, v, START)
    require(all(pre[a]['min_deep'] >= 2 for a in ARMS), 'lost initial deep support')
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    trace = old.depth_trace(d, nodes, u, v)
    active = parent.check_reentry(folder, d, batch, nodes, u, v, trace)
    current = dict(d, grip=active)
    challenge = grid.check_challenge(current, nodes, tcp, v)
    flags = mp.alarm_flags(d)
    require(challenge and len(flags) == 1 and flags[0]['arm'] == challenge['arm'] == 'psm1'
            and flags[0]['frame'] == START, 'unexpected alarm')
    restored = stops.physical_pause(folder, current, challenge, nodes, tcp, rest, u, v)
    require(restored, 'incomplete recovery')
    if challenge['detected']:
        require(grid.recovery(folder, current, challenge, nodes, tcp, rest, u, v) == restored, 'recovery mismatch')
    samples = audit.audit.deep_samples(d, nodes, tcp, u, v)
    pause = parent.support_during_pause(folder, d, nodes, tcp, samples)
    hold = mp.hold_window(folder, d, nodes, tcp, u, v)
    parent.second_depth(folder, d, nodes, u, v, pre, hold)
    r = dict(name=folder.name, group='transfer', setup=setup, initial=support, initial_grip=True, prefix=prefix,
             protocol_sha256=sha(folder/'protocol.json'), result_sha256=sha(folder/'result.json'),
             support_sha256=d['support_sha256'], centre_sha256=d['centre_sha256'], outcome=d['outcome'],
             completed=d['passed'], phase=d['phase'], rejection=d.get('error'), offset_v_mm=d['slot']['offset_v_mm'],
             primary=challenge['alarm'], signal_hit=flags[0]['signals']['slip'], physical_recovery=restored,
             alarms=flags, pause_support=pause, pre=pre, hold=hold, closures=len(d['tissue']['cut_events']),
             pre_pass=True, released=False, both_pass=False, continuous_pass=False)
    if d['phase'] != 'complete':
        parent.check_stop(folder, current, nodes, tcp, u, v, centre, rest, samples, r)
        return r
    require(d['passed'] == bool(challenge['detected'] and r['signal_hit']), 'original alarm result')
    if not d['passed']:
        require(d['error'] == ('incorrect alarm or incomplete recovery' if r['signal_hit']
                               else 'missed expected signal'), 'unexplained refusal')
    r['history'] = prior.replay(current, nodes, tcp, u, v, centre)
    r['mechanics'] = prior.damage(folder, current)
    r['aim'] = audit.check_aim(d, nodes, v)
    r['feedback'] = audit.audit.feedback(current, centre, rest, u, samples)
    post = r['signal_hit'] and all(hold[a]['min_deep'] >= 2 for a in ARMS)
    r.update(released=True, continuous_pass=post, both_pass=post)
    return r


def summarize(rows, primary):
    index = {r['name']: r for r in rows}
    require(len(rows) == 4 and set(index) == {'nominal', run.REPEAT, *run.PAIR}, 'wrong diagnostic slots')
    for name in ('nominal', run.REPEAT):
        keys = ('prefix', 'support_sha256', 'centre_sha256', 'setup', 'phase', 'outcome', 'primary',
                'released', 'both_pass')
        require(all(index[name][k] == primary[name][k] for k in keys), 'control not reproduced')
    a, b = (index[n] for n in run.PAIR)
    require(a['prefix'] == b['prefix'] and a['setup'] == b['setup']
            and a['offset_v_mm'] == -b['offset_v_mm'] == run.SPEC['slip_mm'], 'mismatched pair')
    results = audit.parent.tally([a, b])
    count = sum(r['setup']['reseated'] for r in (a, b))
    return dict(controls_reproduced=2, reseated=count, pair=results, target_met=count == results['both_pass'] == 2)


def verify(root, archive):
    batch = run.manifest()
    _, pin = initial.sources(root, batch)
    report = read(MAIN)
    require(report['batch_sha256'] == batch['comparison_sha256']
            and report['verifier_sha256'] == sha(Path(audit.__file__)) and report['evidence_verified'],
            'different primary comparison')
    primary = {r['name']: r for r in report['cases']}
    previous = {r['name']: r for r in read(run.main.REFERENCE)['cases']}
    rows = []
    for name in batch['cases']:
        row = (score_transfer(root/name, batch, pin) if name in run.PAIR
               else audit.score(root/name, batch, pin, previous, archive))
        row['group'] = 'transfer' if name in run.PAIR else 'control'
        rows.append(row)
    return dict(id=run.SPEC['id'], batch_sha256=pin, parent_sha256=sha(MAIN),
                verifier_sha256=sha(Path(__file__)), evidence_verified=True, **summarize(rows, primary), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = verify(args.root, args.archive)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run.base.write(args.out, report)
    print({k: v for k, v in report.items() if k != 'cases'})
