"""Replay the paired marked bilateral screen, including refusals, from a fresh raw directory."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_bilateral_vision_v2 as second
import run_phase3_bilateral_vision_v3 as third
from run_phase3_bilateral_vision import base, check, cut, digest, optics, pilot, registration, write
import verify_phase2_optics as camera
import verify_bilateral_tension_v1 as tension
import run_bilateral_reserve_v1 as reserve
import run_bilateral_motion_v1 as motion

ARMS = cut.SIDES
MODES = ('fixed', 'feedback')


def bank_pixels(rgb):
    # Left bank of row zero in the registered print palette.
    return int(np.count_nonzero((np.abs(rgb.astype(int)-[32, 235, 35]) <= 2).all(axis=-1)))


def verify_mesh(folder, r, selected):
    snapshots = {}
    for name in selected:
        item = r['checkpoints'][name]
        for arm in ARMS:
            with np.load(folder/f'{arm}_{name}.npz', allow_pickle=False) as z:
                meshes = [(z[k], z[k+'_faces']) for k in cut.grip.FACES]
                contacts = item['contacts'][arm]
                cut.grip.audit.verify(z['nodes'], z['tcp'], *meshes, contacts, r['grip']['layer_m'], 3)
                if name in snapshots:
                    check(np.array_equal(snapshots[name], z['nodes']), 'different jaw exposures')
                snapshots[name] = z['nodes']
                if name == 'loaded':
                    ids = r['preload_ids'][arm]
                    moved = (z['nodes'][ids]-snapshots['closed'][ids])@(-ARMS[arm]*z['u'])
                    mm = float(np.median(moved)*1000)
                    check(mm >= .16 and abs(mm-r['transport_mm'][arm]) < 1e-8, 'transport mismatch')
    return snapshots


def decision(r, step, frame, item, deep, pull, u, origins):
    cfg = r['control']
    args = frame['closures'], frame['tick'], pull, frame['strain']
    taper = motion.limit(bool(r['setup']['actions']), *args, cfg)
    ceiling = reserve.unloading(r['reserve']['rate_active'], *args, dict(cfg, max_step_mm=taper))
    rate = pilot.parent.policy.step_limit(ceiling, r['support_step_mm'], False, deep, item['request_mm'])
    expected = tension.decision(dict(cfg, max_step_mm=rate), r['mode'], pull, frame['strain'])
    check(item['step'] == step and item['tick'] == frame['tick'] and item['closures'] == frame['closures']
          and item['deep'] == deep and item['taper_mm'] == taper and item['reserve_limit_mm'] == ceiling
          and item['step_limit_mm'] == rate and all(item[k] == v for k, v in expected.items()),
          'wrong feedback decision')
    tension.check_motion(item, origins, u)
    return expected['after_mm']


def supports(folder, r, data, batch, final):
    frames, monitor, marks = r['tracking'], r['monitor'], r['checkpoints']
    with np.load(optics.verify(folder/'support.npz', r['support_sha256']), allow_pickle=False) as z:
        xyz, tcp, u, v, rest = (z[k] for k in ('nodes', 'tcp', 'u', 'v', 'rest'))
    if 'setup_sha256' in r:
        optics.verify(folder/'setup.npz', r['setup_sha256'])
    n = len(frames)
    check(n == len(xyz) == len(tcp) == len(monitor) and xyz.shape[1:] == (14, 24, 3)
          and rest.shape == (14,) and np.all(rest > 0), 'incomplete step trace')
    pin = digest(xyz, tcp, u, v, 128)
    check(pin == r['preload_sha256'] == batch['joint']['preload_sha256'][folder.name]
          and all(f['phase'] == 'preload' for f in frames[:128])
          and all(f['phase'] != 'preload' for f in frames[128:]), 'different preload')
    times = np.array([f['time_s'] for f in frames])
    check(np.allclose(np.diff(times), .05, rtol=0, atol=1e-9), 'unmonitored time gap')
    selected = ['closed', 'loaded']+[k for k in marks if k.startswith('hold_') or k == 'ready']
    snapshots = verify_mesh(folder, r, selected)
    for name in selected[1:]:
        pos = np.flatnonzero(times == marks[name]['t'])
        check(len(pos) == 1 and np.array_equal(snapshots[name], xyz[pos[0]].reshape(-1, 3)),
              'mesh evidence differs from trace')
    refs = {a: pilot.live.monitor.reference(marks['closed']['contacts'][a]) for a in ARMS}
    retained = {a: set(refs[a]) for a in ARMS}
    origins = {a: tcp[127, i, :, 3]+s*.0002*u for i, (a, s) in enumerate(ARMS.items())}
    depth, count = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    drain, pull, settled, slots = 0, .2, [], []
    extension = np.linalg.norm(xyz[:, :, 11]-xyz[:, :, 12], axis=2)/rest-1
    for k, (f, m) in enumerate(zip(frames, monitor)):
        c = f['closures']
        check(m['stage'] == 'active' and m['time_s'] == times[k] and m['step_before'] == k
              and c == m['closures'] and 0 <= c <= 4, 'unbound monitoring record')
        deep = pilot.parent.policy.supports(xyz[k], m['contacts'], u, v, r['grip']['layer_m'])
        for i, (a, sign) in enumerate(ARMS.items()):
            cs = m['contacts'][a]
            state = pilot.live.monitor.measure(xyz[k], tcp[k, i], cs, refs[a], retained[a], sign*u, v,
                                               0 if sign == 1 else -1, r['grip']['layer_m'], 3, 2.5,
                                               r['recovery']['slip_mm'])
            check(state['state'] == 'stable' and state == m['health'][a] and len(deep[a]) >= 2
                  and f[a]['ids'] == [p['node'] for p in cs] and state['deepest_mm'] == f[a]['deepest_mm'],
                  'support mismatch')
            retained[a].intersection_update(f[a]['ids'])
            if k == 127:
                check(sorted(retained[a]) == r['preload_ids'][a], 'preload IDs changed')
            depth[a].append(state['deepest_mm'])
            count[a].append(len(deep[a]))
        # The real cut prefix comes from the held structural checkpoint, never
        # from the nominal window label. The seam cannot change between cuts.
        if c and 'hold_'+str(c) not in marks:
            check(c == data['closures'] and r['outcome'] == 'rejected', 'missing earlier inspection')
            prefix = final['prefix_rows']
        else:
            prefix = marks['hold_'+str(c)]['edges']['prefix_rows'] if c else 0
        strain = np.median(extension[k, prefix+2:13])
        check(abs(f['strain']-strain) < 1e-10 and (.02 if c else .04) <= strain <= .25
              and abs(extension[k, 9]-f['fixed_strain']) < 1e-10 and pull == f['pull_mm'],
              'strain or pull mismatch')
        if f['phase'].startswith('review_'):
            slots.append((c, f['tick']))
            if f['tick'] in r['control']['review_ticks']:
                pull = decision(r, k+1, f, r['decisions'][drain], deep, pull, u, origins)
                drain += 1
            if f['tick'] == 30:
                settled.append(float(strain))
    check(slots == [(c, t) for c in range(1, data['closures']+1) for t in range(1, 31)]
          and drain == len(r['decisions']) == 5*data['closures'], 'review schedule mismatch')
    first = r['decisions'][0]['step'] if drain else None
    return dict(steps=n, preload_sha256=pin, through_decision_sha256=digest(xyz, tcp, u, v, first) if first else None,
                min_deepest_mm={a: min(depth[a]) for a in ARMS}, min_deep_nodes={a: min(count[a]) for a in ARMS},
                retained={a: len(retained[a]) for a in ARMS}, transport_mm=r['transport_mm'],
                windows=drain, requests=sum(d['request_mm'] != 0 for d in r['decisions']),
                saturated=sum(d['saturated'] for d in r['decisions']),
                triggers=sum(d['delta_mm'] != 0 for d in r['decisions']), end_pull_mm=pull,
                review_strain=settled)

def review(folder, data, reviews, baseline, edges):
    permit, agree, progress = False, True, []
    for key, rec in reviews.items():
        m = data['captures'][key]
        with camera.file_for(folder, key, data['review_sidecars'][key], True) as s:
            check(s['frame_sha256'].item() == m['sha256'] and s['tick'].item() == m['tick']
                  and s['closures'].item() == m['closures'] and s['closed'].item()
                  and np.array_equal(s['q'], m['q']) and np.array_equal(s['ecm'], m['ecm']),
                  'unbound review')
            state = baseline.score(s['edges'])
            check(base.within_envelope(state, 9), 'review damage outside envelope')
            agree &= rec['prefix'] in (None, state['prefix_rows'])
            progress.append(rec['prefix'])
            if rec['verdict'] == 'TARGET' and rec['prefix'] == 9 and not rec['alternate']:
                tail = data['moves'][m['moves']:]
                permit = (len(tail) == 1 and tail[0]['closed'] and tail[0]['accepted']
                          and data['closed'] and data['ready'] and np.array_equal(s['edges'], edges)
                          and key == list(data['captures'])[-1] and m['closures'] == data['closures']
                          and all(np.allclose(q, data['ready_q'], atol=1e-6, rtol=0)
                                  for q in (data['q'], tail[0]['q'])))
    return dict(agreement=bool(agree), withdrawal=bool(permit)), progress


def isolated(data, nwork, held):
    before, after = data['truth_at_handoff'], data['truth_at_stop']
    return (set(after) <= {'retractor_planning', 'safety_monitor', 'grasp_signal_and_safety_monitor',
                           'tension_until_m6', 'contact_monitor', 'strain_audit', 'scoring'}
            and before['retractor_planning'] == after['retractor_planning']
            and after['scoring'] == dict(nodes=before['scoring']['nodes']+nwork+2*held, tcp=nwork)
            and all('tcp' not in values and ('nodes' not in values or key in
                    ('tension_until_m6', 'strain_audit', 'contact_monitor', 'retractor_planning'))
                    for key, values in after.items() if key != 'scoring'))


def off_centre(edges):
    lost = [sorted((int(a), int(b))) for a, b, live in np.asarray(edges).reshape(-1, 3) if not live]
    return [[a, b] for a, b in lost if a % 24 != 11 or b-a not in (1, 25)]


def score(folder, batch, pin, mode, fk):
    result = folder/'result.json'
    r, protocol = base.load(result), base.load(folder/'protocol.json')
    data = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    check(data['slot'] == r['scenario'] == folder.name and r['mode'] == mode
          and data['registration_sha256'] == r['batch_sha256'] == protocol['batch_sha256'] == pin
          and data['case'] == 'nominal' and data['mode'] == 'control' and not data['event']
          and data['input'] == batch['optical']['plan']['cases'][batch['joint']['view']]
          and r['slot'] == batch['cases'][folder.name] and not r['events']
          and r['physics_sha256'] == base.load(pilot.live.tension.PARENT)['controller_sha256']
          and r['control'] == protocol['control'] == base.load(pilot.live.tension.SPEC)
          and all(protocol[k] == r[k] for k in ('grip', 'placement', 'recovery', 'hashes', 'protocol'))
          and r['dedicated']['exited'] and r['dedicated']['ports_free'], 'changed protocol or live instance')

    # Reconstruct visual observations and decisions before opening any truth sidecar.
    work, reviews = camera.replay(folder, data, fk)
    changed = camera.verify_moves(data, work, fk)
    first = data['captures']['001_work']
    with camera.file_for(folder, '001_work', first) as z:
        bank = bank_pixels(z['rgb'])
    late = camera.evaluate_work(folder, data, work, fk)
    baseline = base.DamageBaseline(base.load(optics.verify(folder/'uncut.json', data['uncut_sha256'])))
    edges = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    state = baseline.score(edges)
    final = {k: v for k, v in state.items() if k not in ('faces', 'separated')}
    extra = off_centre(edges)
    if extra:
        # Preserve an actual rejected cut in the denominator. A recognized
        # failure cannot receive the mechanics or integration gate.
        check(r['outcome'] == 'rejected' and r['error'] == 'off-centre loss %d-%d' % tuple(extra[0])
              and len(r['tissue']['cut_events']) == data['closures']
              and r['tissue']['cut'] + r['tissue']['seam_releases'] == final['newly_dead_edges']
              and not r['tissue']['torn'], 'unexplained off-centre damage')
    else:
        check(final == cut.inspect_edges(baseline, edges, r['tissue'], data['closures'], 9),
              'mechanical endpoint mismatch')
    history = supports(folder, r, data, batch, final)
    gates, progress = review(folder, data, reviews, baseline, edges)
    holds = sum(k.startswith('hold_') for k in r['checkpoints'])
    released = all('release_'+str(i) in r['checkpoints'] and not any(
        r['checkpoints']['release_'+str(i)]['counts'].values()) for i in range(5))
    exact = not extra and cut.exact_endpoint(final, 9)
    if exact:
        tension.parent.check_table(baseline, edges, 9)
    gates.update(support=True, isolation=isolated(data, len(work), holds),
                 mechanics=(not extra and len(r['rcm']) == 4 and data['closures'] <= 4
                            and all(m['accepted'] for m in data['moves'])
                            and all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005
                                    for s in r['rcm'])),
                 endpoint=bool(exact and data['state'] == 'DONE'), release=bool(released and r['phase'] == 'complete'),
                 optical_limit=bool(late) and all(s['valid'] and s['active_mm'] <= camera.LIMIT for s in late),
                 optical_feedback=changed >= 2)
    check(r['passed'] == (r['outcome'] == 'completed') and r['outcome'] in ('completed', 'rejected'),
          'incomplete trial')
    return dict(name=folder.name, mode=mode, result_sha256=base.sha256(result), run_sha256=r['run_sha256'],
                controller_sha256=r['controller_sha256'], first_work_sha256=first['sha256'],
                bank_pixels=bank, marker=first['v3_marker']['valid'], chart=work['001_work']['valid'],
                exposures=len(data['captures']), closures=data['closures'], progress=progress,
                final=final, off_centre=extra, state=data['state'], reason=r.get('error') or data['reason'], gates=gates,
                support=history, late=late, optical_checks=changed, verified=bool(r['passed'] and all(gates.values())))


def compare(a, b):
    check(a['name'] == b['name'] and (a['mode'], b['mode']) == MODES
          and a['support']['triggers'] == 0, 'not a fixed/feedback pair')
    matched = (a['first_work_sha256'] == b['first_work_sha256']
               and a['support']['preload_sha256'] == b['support']['preload_sha256']
               and a['support']['through_decision_sha256'] is not None
               and a['support']['through_decision_sha256'] == b['support']['through_decision_sha256'])
    verdict = 'unmatched'
    if matched:
        verdict = 'tie' if a['verified'] == b['verified'] else ('win' if b['verified'] else 'loss')
    result = dict(name=a['name'], matched=matched, outcome=verdict, triggers=b['support']['triggers'])
    if matched and a['verified'] and b['verified']:
        check(all(len(t['support']['review_strain']) == 4 for t in (a, b)), 'missing strain endpoint')
        result['review_mae'] = {t['mode']: float(np.mean(np.abs(np.asarray(t['support']['review_strain'])-.110)))
                                for t in (a, b)}
    return result


def verify(root):
    saved = base.load(root/'registration.json')
    choices = {'phase3_bilateral_vision_v1': registration, 'phase3_bilateral_vision_v2': second.registration,
               'phase3_bilateral_vision_v3': third.registration}
    name = saved['joint']['id']
    check(name in choices, 'unregistered version')
    batch = choices[name]()
    check(base.sha256(root/'registration.json') == optics.digest(batch), 'registration drift')
    fk, rows = camera.model(), []
    for mode in MODES:
        pin = optics.digest(dict(batch, mode=mode))
        path = root/mode
        outcomes = base.load(path/'outcomes.json')
        check(base.sha256(path/'registration.json') == pin and set(outcomes) == set(batch['cases']),
              'incomplete pair')
        for case in batch['cases']:
            check(outcomes[case] == base.load(path/case/'result.json')['outcome'], 'outcome changed')
            rows.append(score(path/case, batch, pin, mode, fk))
    check(len({r['controller_sha256'] for r in rows}) == 1, 'mixed simulation stages')
    pairs = [compare(*(r for r in rows if r['name'] == case)) for case in batch['cases']]
    verified = sum(r['verified'] for r in rows)
    return dict(id=name, registration_sha256=optics.digest(batch), verifier_sha256=base.sha256(Path(__file__)),
                scheduled=len(rows), verified=verified, integration_verified=verified == 4 and all(
                    p['matched'] for p in pairs), pairs=pairs, cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, report)
    print(report['id'], report['verified'], '/', report['scheduled'], report['pairs'])
