"""Score the locked P1 review predictions against native, independently traced cuts."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

import lock_phase4_plain_read as lock
from verify_phase4_uncut import audit, joint, ROOT, base, check, cut
import run_phase4_plain_pairs as live

LOCK = ROOT/'validation/task/phase4_plain_read_v1'
KEYS = [f'{i:03d}_'+('review' if i%2 else 'work') for i in range(10)]


def loaded():
    files = base.load(LOCK/'lock.json')
    check(set(files) == {'registration.json', 'predictions.json'}
          and all(base.sha256(LOCK/k) == v for k, v in files.items())
          and lock.register() == base.load(LOCK/'registration.json'), 'prediction seal mismatch')
    return base.load(LOCK/'predictions.json')


def endpoint(state):
    n, far, partial = (state[k] for k in ('prefix_rows', 'farthest_row_end', 'farthest_partial_row_end'))
    if (n, far, partial) == (8, 8, 9):
        return 'PARTIAL', n
    if n == far == partial and n in (0, 3, 5, 7, 9):
        return 'FULL' if n else 'UNCUT', n
    return 'OFF_TARGET', n


def reference_model():
    cal = base.load(base.FK)['calibration']
    return base.CutterFK(**{k:np.array(v) if isinstance(v, list) else v for k, v in cal.items()})


def inspect(folder, reg, pred, model):
    r = base.load(folder/'result.json')
    d = base.load(joint.optics.verify(folder/'run.json', r['run_sha256']))
    item = dict(name=folder.name, result_sha256=base.sha256(folder/'result.json'),
                run_sha256=r['run_sha256'], outcome=r['outcome'], passed=False)
    check(base.sha256(folder.parent/'registration.json') == r['batch_sha256'] == d['registration_sha256']
          and r['slot'] == reg['cases'][folder.name] and d['slot'] == folder.name, 'case mismatch')
    if r['outcome'] != 'completed':
        item.update(phase=r['phase'], reason=r.get('error'))
        return item
    plain = r['plain']
    probe = reg['probes'][folder.name]
    check(d['mode'] == 'mechanical_acquisition' and not d['authorized'] and not r['events']
          and list(d['captures']) == list(pred) == KEYS and d['closures'] == 4
          and r['passed'] and d['closed'] and d['state'] == 'HELD_FOR_SCORING'
          and plain['skins'] == [1196, 144] and plain['sheet'].get('guide_band_m') == probe['band']
          and not plain['axis_spheres'] and plain['removed'] == ['psm2_TipMarker']
          and not plain['tcp_proxy']['layer_after']
          and not plain['tcp_proxy']['properties_after'] & plain['tcp_proxy']['render_bit']
          and len(r['moves']) == 17 and all(m['accepted'] for m in r['moves'])
          and [k for k, m in enumerate(r['moves']) if not m['closed']] == [2, 6, 10, 14]
          and all(m['q'] == r['moves'][0]['q'] for m in r['moves'][::4])
          and min(r['room_mm']) > 0 and len(r['room_mm']) == 4, 'acquisition protocol')
    initial = base.load(folder/'uncut.json')
    baseline = cut.DamageBaseline(initial)
    final = base.load(joint.optics.verify(folder/'final.json', r['final_sha256']))
    state = cut.inspect_edges(baseline, final, r['tissue'], 4, 9)
    # The non-default bands have no historical reference. Bind the audit
    # to the measured preload and then require paired trace identity below.
    batch = deepcopy(reg)
    pins = batch['joint']['preload_sha256']
    if pins[folder.name] is None:
        pins[folder.name] = r['preload_sha256']
    support = audit.supports(folder, r, d, batch, state)
    check(min(support['retained'].values()) >= 3 and min(support['min_deep_nodes'].values()) >= 2
          and support['steps'] == 672 and not support['triggers'], 'lost continuous support')
    times = np.asarray([t['time_s'] for t in r['tracking']])
    with np.load(folder/'support.npz', allow_pickle=False) as f:
        xyz = f['nodes']
        end = np.flatnonzero(times == d['captures'][KEYS[7]]['stamp']).item()+1
        trace = joint.digest(xyz, f['tcp'], f['u'], f['v'], end)
    reviews, landmarks, prior = [], [], initial
    for i, key in enumerate(KEYS):
        meta, obs = d['captures'][key], pred[key]
        check(meta['sha256'] == obs['sha256'] == base.sha256(folder/(key+'.npz'))
              and meta['closed'] == (i == 0 or i%2 == 1), 'unbound image')
        side = joint.optics.verify(folder/'scoring'/(key+'.npz'), d['scoring_sidecars'][key]['sha256'])
        stamp = meta['stamp']
        with np.load(side, allow_pickle=False) as f:
            q, tcp, grid, edges = (f[k] for k in ('q', 'tcp', 'nodes', 'edges'))
            check(f['frame_sha256'].item() == obs['sha256'] and stamp == f['stamp'].item()
                  and np.array_equal(grid, xyz[np.flatnonzero(times == stamp).item()])
                  and np.allclose(f['grip'], 0. if meta['closed'] else .5, rtol=0, atol=1e-6),
                  'unbound scoring evidence')
        answer = obs['result']
        if i%2:
            truth = baseline.score(edges)
            label = endpoint(truth)
            if i > 1:
                snap = r['checkpoints']['hold_'+str(i//2)]
                check(snap['t'] == stamp and cut.inspect_edges(baseline, edges, snap['stats'], i//2, 9)
                      == snap['edges'], 'damage accounting mismatch')
            check(i == 9 or label == [('UNCUT', 0), ('FULL', 3), ('FULL', 5), ('FULL', 7)][i//2],
                  'unexpected precontrast prefix')
            reviews.append(dict(key=key, actual=list(label), prediction=[answer['verdict'], answer['prefix']],
                                correct=label == (answer['verdict'], answer['prefix']), ms=obs['ms']))
            prior = edges
        else:
            check(np.array_equal(edges, prior), 'unexplained change before cut')
            if i:
                check(stamp == r['tissue']['cut_events'][i//2-1]['t']
                      and np.array_equal(q, d['q_before_closure'][i//2-1]), 'preclosure pose mismatch')
            pose = model.pose(q)
            check(np.linalg.norm(pose[:, 3]-tcp[:, 3]) < .00005, 'uncalibrated fixture')
            if i == 8:
                item['preclose_fk_m'] = pose[:, 3].tolist()
            record = dict(key=key, visible=answer['visible'], ms=obs['ms'])
            if answer['visible']:
                R, t = np.asarray(meta['cam_R']), np.asarray(meta['cam_t'])
                error = R@answer['observed_m']+t-tcp[:, 3]
                bias = R@answer['fixed_edge_m']+t-grid[-1, 11:13].mean(0)
                record.update(raw_tip_distance_mm=float(1000*np.linalg.norm(error)),
                              far_edge_error_mm=float(1000*np.linalg.norm(bias)))
            landmarks.append(record)
    check(np.array_equal(prior, final), 'damage after final exposure')
    item.update(through_three_sha256=trace, support=support, reviews=reviews, work=landmarks,
                actual=endpoint(state)[0], damage=state, blade_commands=r['moves'][:13],
                passed=all(c['correct'] and c['ms'] <= 200 for c in reviews)
                and all(c['visible'] for c in landmarks))
    return item


def verify(root):
    predictions = loaded()
    reg = base.load(root/'registration.json')
    check(reg == live.registration() and list(predictions) == list(reg['cases']), 'acquisition drift')
    model = reference_model()
    rows = [inspect(root/name, reg, pred, model) for name, pred in predictions.items()]
    pairs = []
    for idx, band in enumerate(reg['acquisition']['bands_m']):
        a, b = rows[2*idx:2*idx+2]
        entry = dict(band_m=band, matched=False)
        if 'actual' in a and 'actual' in b:
            delta = float(np.linalg.norm(np.subtract(a['preclose_fk_m'], b['preclose_fk_m']))*1000)
            same = a['through_three_sha256'] == b['through_three_sha256'] and a['blade_commands'] == b['blade_commands']
            entry.update(fk_mm=delta, same_history=same,
                         matched=same and delta <= .15 and {a['actual'], b['actual']} == {'PARTIAL', 'FULL'})
        a.pop('blade_commands', None)
        b.pop('blade_commands', None)
        pairs.append(entry)
    return dict(id='phase4_plain_read_v1', registration_sha256=base.sha256(root/'registration.json'),
                lock_sha256=base.sha256(LOCK/'lock.json'), verifier_sha256=base.sha256(Path(__file__)),
                sources=reg['acquisition_sources'], pairs=pairs, episodes=rows,
                review_screen=all(p['matched'] for p in pairs) and all(r['passed'] for r in rows),
                calibrated_work=False, optical_control=False, qualification=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root)
    lock.write(args.out, report)
    print('P1 review screen', report['review_screen'], report['pairs'])
