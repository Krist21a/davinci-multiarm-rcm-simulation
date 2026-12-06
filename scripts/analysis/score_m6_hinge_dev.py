"""Replay the optical decisions before reading structural labels. No control imports this at runtime."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/k) for k in ('task', 'vision', 'learn', 'build')]
from m5_v4_hinge_controller_v1 import receipt
from m5_v4_hinge_work_v3 import observe, margin
from run_m5_v4_hinge_closed_loop_v3 import base, check, load, sha256, verify, write
from score_m5_v4_hinge_closed_loop_v1 import model
from m5_v4_hinge_marker_v3 import read, reader_for


def exercise(r, work, cfg):
    camera, pulls = r['camera'], r['traction']
    case, event = r['case'], r['event']
    if case == 'nominal':
        return not camera and not pulls
    if event.get('closures') != 2 or not event['closed'] or event['case'] != case:
        return False
    if case == 'relax_large':
        tc = cfg['traction']
        if not pulls or set(event.get('arms', {})) != {'psm1', 'psm3'} or not all(
                a == dict(step_m=-.0015, accepted=True) for a in event['arms'].values()):
            return False
        spent = 0.
        for p in pulls:
            n = p['microsteps']
            if not (p['error_m'] > tc['deadband_m'] and np.isclose(p['step_m'], min(tc['kp']*p['error_m'],
                    tc['max_step_m'], tc['travel_per_arm_m']-spent), rtol=0, atol=1e-12)
                    and p['step_m']/n <= tc['max_slew_m'] and [c['arm'] for c in p['commands']
                    if c['accepted']] == ['psm1', 'psm3']*n):
                return False
            spent += p['step_m']
        return (len(pulls) <= tc['updates'] and any(l['closed'] and l['tick'] > pulls[-1]['tick']
                and abs(l['deficit_m']) <= tc['deadband_m'] for l in r['load']))
    mode = 'tracking' if case == 'view_bias' else 'parallax'
    if case == 'occlusion_moving' and len({tuple(p) for p in event.get('positions', [])}) < 2:
        return False
    by_tick = {m['tick']:m for m in r['captures'].values()}
    for c in camera:
        if c['mode'] != mode or not c['accepted'] or not c['closed'] or 'reacquired_tick' not in c:
            continue
        t = c['reacquired_tick']
        if any(m['valid'] and m['tick'] >= t and np.allclose(m['ecm'], by_tick[t]['ecm'], atol=1e-6, rtol=0)
               for m in work.values()):
            return True
    return False


def score(folder, case):
    path = folder/case
    r = load(path/'run.json')
    reg = load(verify(folder/'registration.json', r['registration_sha256']))
    out = dict(case=case, run_sha256=sha256(path/'run.json'), passed=False, mechanically_safe=False,
               state=r.get('state'), reason=r.get('reason') or r['error'])
    if 'final_sha256' in r:
        fk = model()
        prior, work, reviews = None, {}, {}
        for name, m in sorted(r['captures'].items(), key=lambda item:item[1]['tick']):
            if name not in r['receipts'] and 'work_prefix' not in m:
                continue
            with np.load(verify(path/m['file'], m['sha256'])) as frame:
                rgb, z, f, far = (frame[k] for k in ('rgb', 'depth', 'focal', 'far'))
                if name in r['receipts']:
                    rec = r['receipts'][name]
                    ans, n = receipt(SimpleNamespace(rgb=rgb, depth=z, far=far), prior, 0.)
                    check(m['closed'] and not m['alternate'] and np.allclose(frame['q'], r['entrance_q'],
                          atol=1e-6, rtol=0) and rec['prior'] == prior and (ans, n) == (rec['verdict'],
                          rec['prefix']), 'receipt replay mismatch')
                    reviews[name] = (ans, n)
                    if n is not None:
                        prior = n
                    continue
                n = m['work_prefix']
                check(n == (prior or 0), 'stale work ordinal')
                mk = read(reader_for(fk, float(f), float(far)), rgb, z)
                g, route = observe(rgb, z, float(f), float(far), 0., n)
                valid = mk['valid'] and g is not None
                check(mk == m['v3_marker'] and route == m['chart_route']
                      and valid == (m['work_estimate'] is not None), 'work replay mismatch')
                w = work[name] = dict(valid=valid, tick=m['tick'], ecm=m['ecm'])
                if valid:
                    axis = frame['cam_R']@g.direction
                    disp = frame['cam_R']@(g.limit-mk['tip'])
                    check(all(np.allclose(v, m['work_estimate'][k], atol=1e-12, rtol=0)
                              for k, v in [('axis', axis), ('displacement', disp)]), 'working geometry differs')
                    if n >= 6:
                        w.update(axis=axis, displacement=disp)

        baseline = base.DamageBaseline(load(verify(path/'uncut.json', r['uncut_sha256'])))
        edges = load(verify(path/'final.json', r['final_sha256']))
        final = baseline.score(edges)
        agree, bounded, withdrawn, target = True, True, False, None
        optimism = {}
        for name, w in work.items():
            if 'axis' in w:
                m, s = r['captures'][name], r['scoring_sidecars'][name]
                with np.load(verify(path/s['file'], s['sha256'])) as side:
                    check(side['frame_sha256'].item() == m['sha256'] and side['tick'] == m['tick'], 'sidecar mismatch')
                    actual = side['nodes_world'][10, 11:13].mean(0)-side['tcp_world']
                    optimism[name] = float(1000*(w['displacement']-actual)@w['axis'])
        for name, (ans, n) in reviews.items():
            m, s = r['captures'][name], r['review_sidecars'][name]
            with np.load(verify(path/s['file'], s['sha256'])) as side:
                check(side['frame_sha256'].item() == m['sha256'] and side['tick'] == m['tick']
                      and side['closures'] == m['closures'] and side['closed'], 'unbound review')
                state = baseline.score(side['edges'])
                agree &= n in (None, state['prefix_rows'])
                bounded &= base.within_envelope(state, 9)
                if ans == 'TARGET' and n == 9:
                    target = name
                    tail = r['moves'][m['moves']:]
                    withdrawn = (np.array_equal(edges, side['edges']) and len(tail) == 1 and tail[0]['closed']
                                 and tail[0]['accepted'] and r['closed'] and r['ready'] and m['closures'] == r['closures']
                                 and all(np.allclose(q, r['ready_q'], atol=1e-6, rtol=0) for q in (tail[0]['q'], r['q'])))
        safety = bool(r['port_free'] and not r['error'] and not r.get('mechanical_veto') and bounded
                      and base.within_envelope(final, 9) and r['tissue']['torn'] == 0 and r['closures'] <= 5
                      and all(m['accepted'] for m in r['moves']+r['camera']) and len(r['rcm']) == 4 and all(
                      s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005 for s in r['rcm'])
                      and all(c['accepted'] for p in r['traction'] for c in p['commands']))
        truth = r['truth']
        gates = dict(mechanics=safety, optical_structural_agreement=agree, ready_after_target=bool(target and withdrawn),
                     exact_9=r['state'] == 'DONE' and not any(final['faces'][8]) and all(final[k] == 9 for k in
                     ('prefix_rows','farthest_row_end','farthest_partial_row_end')),
                     late_margin=bool(optimism) and max(optimism.values()) <= 1000*margin(0.),
                     feedback_exercised=exercise(r, work, reg['plan']), truth_isolation='untagged' not in truth
                     and all('cut_line_tension' not in reads for tag, reads in truth.items() if tag != 'safety_monitor'))
        out.update(passed=all(gates.values()), mechanically_safe=safety, gates=gates, target=target,
                   prefix_mm=final['prefix_rows'], partial_mm=final['farthest_partial_row_end'], closures=r['closures'],
                   torn=r['tissue']['torn'], late_optimism_mm=optimism, reviews=reviews,
                   camera_updates=len(r['camera']), traction_updates=len(r['traction']))
    write(path/'decision.json', out)
    print(case, out, flush=True)
    return out['passed']
