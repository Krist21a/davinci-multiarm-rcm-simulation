"""Independent preload and transfer replay for the bilateral milestone."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

import verify_bilateral_reserve_v1 as reserve
from verify_bilateral_reserve_v1 import (ARMS, grid, initial, old, original, previous, prior,
                                          read, require, sha)
import run_bilateral_transfer_v1 as run


def initial_motion(folder, d, before, frames, u, stage='candidate_0'):
    with np.load(folder/f'psm3_{stage}.npz', allow_pickle=False) as z:
        closed = z['nodes']
    result = {}
    for arm, sign in ARMS.items():
        ids = {c['node'] for c in d['checkpoints'][stage]['contacts'][arm]}
        ids.intersection_update(c['node'] for c in frames[0]['contacts'][arm])
        require(len(ids) >= 3, 'insufficient persistent contacts')
        ix = sorted(ids)
        result[arm] = float(np.median((before.reshape(-1, 3)[ix]-closed[ix])@(-sign*u))*1000)
    return result


def probe_replay(folder, d, nodes, u):
    setup = d['setup']
    probes = setup['probes']
    retried = len(probes) == 2
    recorded = d['transfer']['observations']
    require(1 <= len(probes) == len(recorded) <= 2, 'unregistered probe count')
    if retried:
        with np.load(folder/'setup.npz', allow_pickle=False) as z:
            first = z['nodes'][setup['actions'][-1]['start']-2]
        frames = setup['rejected_probe']['monitor']
    else:
        first, frames = nodes[0], d['monitor']
    early = initial_motion(folder, d, first, frames, u)
    require(early == recorded[0], 'incorrect first-step motion')
    moved = probes[0]['moved_mm']
    deficient = original.policy.deficient(moved, .05*.8)
    warning = deficient is None and early['psm3'] < .9*.05 and moved['psm3'] < .05
    expected = 'psm3' if warning else deficient
    require(probes[0]['deficient'] == expected and retried == bool(expected), 'incorrect retry')
    if retried:
        require(initial_motion(folder, d, nodes[0], d['monitor'], u, 'candidate_1') == recorded[1],
                'incorrect repeat reading')
    return warning


def support_decision(folder, d, nodes, u, v):
    entry = reserve.entry_margin(folder, d, u, v)
    log = d['transfer']
    with np.load(folder/'psm1_entry.npz', allow_pickle=False) as z:
        ids = [item['node'] for item in d['reserve']['points']]
        distances = (z['nodes'][ids]-z['tcp'][:, 3])@v*1000
    one_side = len(ids) >= 2 and not min(distances) <= 0 <= max(distances)
    extra = one_side and not entry['reserve_correction']
    require(log['edge_mm'] == distances.tolist() and log['recenter'] == extra, 'invalid placement decision')
    reseat = extra or entry['reserve_correction'] or len(ids) == 1
    require(('reseat' in d['setup']) == reseat, 'unjustified reposition')
    warning = probe_replay(folder, d, nodes, u)
    return dict(**entry, recenter=extra, reseated=reseat, warning=warning,
                first_mm=log['observations'][0], probe_mm=d['setup']['probes'][0]['moved_mm'])


def combined_setup(folder, d, nodes, tcp, u, v, warning):
    """Independently check PSM1 reposition, PSM3 warning or miss, and the repeat."""
    setup, cfg = d['setup'], d['adaptation']
    stages = ['entry', 'candidate_0', 'candidate_1']
    seen = [previous.observed(folder, d, s, u, v) for s in stages]
    require(seen == setup['deep_observations'] and len(seen[0]['ids']['psm1']) >= 1
            and len(seen[0]['ids']['psm3']) >= 2 and all(len(x) >= 2 for row in seen[1:]
            for x in row['ids'].values()), 'incorrect deep gates')
    grip = deepcopy(d['grip'])
    for arm in ARMS:
        p = grip['arms'][arm]
        p['close_rad'] = original.policy.thickness_angle(cfg, p['close_rad'], grip['layer_m'])
    p = grip['arms']['psm1']
    delta = (3.2-p['depth_mm'])*u+(1.4-p['shift_mm'])*v
    ids = previous.project(folder/'psm1_entry.npz', delta, grip['layer_m'])
    require(len(ids) >= 2 and 0 < np.linalg.norm(delta) <= .7 and setup['reseat'] ==
            dict(depth_mm=3.2, shift_mm=1.4, projected_ids=ids, delta_mm=delta.tolist()), 'projection')
    first = dict(kind='reseat', arm='psm1', start=0, end=14, previous=p['depth_mm'], target=3.2,
                 previous_shift=p['shift_mm'], target_shift=1.4)
    p.update(depth_mm=3.2, shift_mm=1.4)
    entry = d['checkpoints']['entry']
    ready = read(run.study.ROOT/'config/task/m5_v3_frozen_fixture_v1.json')['ready_q']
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
    require((warning or moved['psm3'] < .05*.8) and moved['psm1'] >= .05*.8, 'wrong transfer refusal')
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
    require(min(passed.values()) >= .05*.8 and len(setup['probes']) == 2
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


def setup_replay(folder, d, nodes, tcp, u, v, decision):
    setup = d['setup']
    if not decision['reseated']:
        require(not decision['warning'], 'additional unverified adjustment')
        return previous.setup_replay(folder, d, nodes, tcp, u, v, None, None)
    if len(setup['probes']) == 2:
        return combined_setup(folder, d, nodes, tcp, u, v, decision['warning'])
    observed = [previous.observed(folder, d, stage, u, v) for stage in ('entry', 'candidate_0')]
    require(observed == setup['deep_observations'] and len(observed[0]['ids']['psm3']) >= 2
            and min(map(len, observed[1]['ids'].values())) >= 2, 'unverified deep observations')
    return dict(previous.check_reseat(folder, d, nodes, tcp, u, v), reseated=True, deep_observations=observed)


def transport_curve(folder, d, nodes, u):
    with np.load(folder/'psm1_closed.npz', allow_pickle=False) as z:
        closed = z['nodes']
    result = {}
    for arm, sign in ARMS.items():
        ids = {c['node'] for c in d['checkpoints']['closed']['contacts'][arm]}
        mm = []
        for k, rec in enumerate(d['monitor'][:128]):
            ids.intersection_update(c['node'] for c in rec['contacts'][arm])
            require(len(ids) >= 3, 'lost persistent contact')
            ix = sorted(ids)
            mm.append(float(1000*np.median((nodes[k].reshape(-1, 3)[ix]-closed[ix])@(-sign*u))))
        require(len(mm) == 128 and sorted(ids) == d['preload_ids'][arm]
                and abs(mm[-1]-d['transport_mm'][arm]) < 1e-9, 'transport mismatch')
        result[arm] = mm
    return result


def score(folder, batch, pin, archive, source):
    d = initial.registration(folder, batch, pin)
    nodes, tcp, u, v = initial.entry(folder, d)
    name = folder.name
    require(not any(d[k] for k in ('moves', 'events', 'decisions'))
            and not any(d['tissue'][k] for k in ('cut', 'cut_events', 'seam_releases'))
            and read(folder/'uncut.json') == read(folder/'final.json'), 'unexpected cut or damage')
    prev = archive/name
    require(sha(prev/'result.json') == source['result_sha256']
            and sha(prev/'support.npz') == source['support_sha256'] and all(
                sha(folder/f'{arm}_entry.npz') == sha(prev/f'{arm}_entry.npz') for arm in ARMS),
            'different baseline entry')
    with np.load(prev/'support.npz', allow_pickle=False) as z:
        require(old.prefix(prev, read(prev/'result.json'), z['nodes'], z['tcp']) == source['prefix'],
                'unverified archive')
        replicated = np.array_equal(nodes, z['nodes'][:128]) and np.array_equal(tcp, z['tcp'][:128])
    decision = support_decision(folder, d, nodes, u, v)
    setup = setup_replay(folder, d, nodes, tcp, u, v, decision)
    effective = dict(d, grip=d['effective_grip'])
    passed, support = grid.initial_support(folder, effective)
    result = dict(name=name, decision=decision, setup=setup, initial=support, replicated=replicated,
                  result_sha256=sha(folder/'result.json'), protocol_sha256=sha(folder/'protocol.json'),
                  support_sha256=d['support_sha256'], centre_sha256=d['centre_sha256'],
                  previous_transport_mm=source['initial']['psm3']['transport_mm'],
                  previous_margin_mm=(source.get('pre') or source['preload_only'])['psm1']['second_margin_mm'],
                  released=False, qualified=False)
    if not passed:
        old.preload_stop(folder, effective, result, nodes, tcp, u, v)
        return result
    require(d['passed'] and setup['accepted'] and d['phase'] == 'complete', 'unverified release')
    initial.preload(folder, d, nodes, tcp, u, v)
    hold = initial.initial_window(folder, d, nodes, tcp, u, v, 128)
    result.update(hold=hold, released=True, transport_mm=transport_curve(folder, d, nodes, u))
    result['qualified'] = all(hold[arm]['min_deep'] >= 2 for arm in ARMS) and hold['psm1']['second_margin_mm'] >= .05
    return result


def summarize(rows, batch):
    require(len(rows) == len(batch['cases']) and {r['name'] for r in rows} == set(batch['cases']), 'case count')
    for row in rows:
        ok = (row['released'] and row['hold']['frames'] == 129
              and row['hold']['psm1']['second_margin_mm'] >= .05
              and all(row['hold'][arm]['min_deep'] >= 2 and len(row['transport_mm'][arm]) == 128
                      and row['transport_mm'][arm][-1] == row['initial'][arm]['transport_mm'] >= .16
                      for arm in ARMS))
        require(ok == row['qualified'], 'unsupported transfer claim')
    controls = batch['transfer']['controls']
    matches = sum(r['replicated'] for r in rows if r['name'] in controls)
    return dict(scheduled=len(rows), qualified=sum(r['qualified'] for r in rows), controls_matched=matches,
                target_met=matches == len(controls) and all(r['qualified'] for r in rows))


def verify(root, archive):
    batch = run.manifest()
    _, pin = initial.sources(root, batch)
    sources = {s['name']: s for s in read(run.guard.STRESS)['cases']}
    rows = [score(root/n, batch, pin, archive, sources[n]) for n in batch['cases']]
    return dict(id=batch['transfer']['id'], verifier_sha256=sha(Path(__file__)), batch_sha256=pin,
                evidence_verified=True, **summarize(rows, batch), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run.base.write(args.out, report)
    print({k: report[k] for k in ('scheduled', 'qualified', 'controls_matched', 'target_met')})
