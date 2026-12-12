"""Replay image decisions first. Join separate structural and tool evidence for scoring only."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase2_optics as run
from run_phase2_optics import base, check, load, parent, verify, write
from m5_v4_hinge_controller_v1 import receipt
from m5_v4_hinge_work_v3 import margin
from score_m5_v4_hinge_closed_loop_v1 import model

LIMIT = 1000*margin(0.)


def close(a, b):
    return np.allclose(a, b, atol=1e-12, rtol=0)


def file_for(folder, name, meta, side=False):
    local = ('scoring/' if side else '')+name+'.npz'
    check(meta['file'] == local and Path(name).name == name, 'exposure path')
    return np.load(verify(folder/local, meta['sha256']), allow_pickle=False)


def observation(frame, meta, fk, control):
    rgb, depth, R, t, q = (frame[k] for k in ('rgb', 'depth', 'cam_R', 'cam_t', 'q'))
    focal, far, n = float(frame['focal']), float(frame['far']), meta['work_prefix']
    marker = parent.read(parent.reader_for(fk, focal, far), rgb, depth)
    chart, route = parent.observe(rgb, depth, focal, far, 0., n)
    check(marker == meta['v3_marker'] and route == meta['chart_route'], 'different optical evidence')
    if not marker['valid'] or chart is None:
        check(meta['work_estimate'] is None and 'applied' not in meta, 'unobserved command')
        return dict(q=q, valid=False)
    # Independent projection of all four corners in the working camera frame.
    u = chart.direction
    corners = np.array([[i, j, 0.] for i in (-.5, .5) for j in (-.5, .5)])
    extent = 0. if n < 6 else float(-(corners@u).min()*chart.limit[2]/focal)
    apply = control and n >= 6
    check(close(extent, meta['pixel_m']) and meta['applied'] is apply, 'incorrect pixel correction')
    check(np.linalg.det(R) > 0 and np.allclose(R.T@R, np.eye(3), atol=1e-6), 'camera transform')
    axis = parent.v7.unit(R@u)
    tip = R@marker['tip']+t
    limit = R@chart.limit+t
    estimate = limit-tip-extent*axis*int(apply)
    saved = meta['work_estimate']
    check(close(axis, saved['axis']) and close(estimate, saved['displacement']), 'image estimate differs')
    return dict(q=q, valid=True, axis=axis, tip=tip, limit=limit, delta=extent, aim=R@chart.aim+t,
                jaw=parent.v7.unit(R@marker['jaw_axis']), hinge=parent.v7.unit(R@marker['opening_axis']),
                estimate=estimate)


def replay(folder, data, fk):
    work, reviews, prior = {}, {}, None
    for tick, (name, m) in enumerate(data['captures'].items(), 1):
        check(m['tick'] == tick and m['sigma'] == 0 and not m['shutter'], 'unregistered exposure')
        with file_for(folder, name, m) as image:
            if name in data['receipts']:
                rec = data['receipts'][name]
                frame = SimpleNamespace(rgb=image['rgb'], depth=image['depth'], far=float(image['far']))
                verdict, n = receipt(frame, prior, 0.)
                check(m['closed'] and np.allclose(image['q'], data['entrance_q'], atol=1e-6, rtol=0)
                      and np.array_equal(image['q'], m['q']) and rec['prior'] == prior
                      and rec['alternate'] == m['alternate'] and (verdict, n) == (rec['verdict'], rec['prefix']),
                      'unbound optical review')
                reviews[name] = rec
                if n is not None and not m['alternate']:
                    prior = n
            else:
                check(m['work_prefix'] == (prior or 0) and not m['alternate'] and
                      close(m['ecm'], [data['input']['work_yaw_deg'], 0., .08]), 'wrong work pose or prefix')
                work[name] = observation(image, m, fk, data['mode'] == 'control')
    check(set(work) == set(data['scoring_sidecars']) and
          set(reviews) == set(data['receipts']) == set(data['review_sidecars']), 'incomplete exposures')
    return work, reviews


def verify_moves(data, work, fk):
    checks = {c['tick']: c for c in data['clearances']}
    check(len(checks) == len(data['clearances']), 'duplicate sweep check')
    pending, closures, changed = None, 0, 0
    for name, w in work.items():
        m = data['captures'][name]
        entry = checks.pop(m['tick'], None)
        if entry is None:
            continue
        check(w['valid'] and entry['closed'] == m['closed'], 'unbound sweep')
        v, h, jaw = w['axis'], w['hinge'], w['jaw']
        rotation = np.column_stack((h, np.cross(jaw, h), jaw))
        bounds = [parent.v7.sweep_projection(rotation@a, parent.v7.unit(rotation@b), np.zeros(3), v)
                  for a, b in fk.blade_local()]
        room = float(w['estimate']@v)-max(bounds)-.0003-margin(0.)
        cap = .001*data['input']['first_mm']
        allowed = min(room, cap+.00015) if m['closed'] and not m['work_prefix'] else room
        check(close([room, allowed], [entry['room_m'], entry['allowed_m']]), 'sweep room differs')
        if m['applied'] and w['delta'] > 0:
            changed += 1
        if m['closed']:
            amount = min(.003 if m['work_prefix'] == 0 else .002, .001*(9-m['work_prefix']),
                         float((w['aim']-w['tip'])@v)/(jaw@v), allowed-.00015)
            point = fk.pose(w['q'])[:, 3]+amount*jaw
            pending = (m['moves'], w['q'], point, jaw, h, amount)
        elif room >= -1.e-12:
            check(pending is not None, 'missing planning image')
            index, previous, point, axis, hinge, amount = pending
            limits = np.asarray(data['tool_limits'])
            check(limits.shape == (2, 6) and np.all(limits[0] < limits[1]), 'tool limits')
            answer = parent.v7.ik.solve(fk.pose, previous, limits, point, axis, hinge, axis_col=2, yaw_col=0)
            move = data['moves'][index]
            check(amount >= .0002 and index+1 == m['moves'] and not move['closed']
                  and np.allclose(move['q'], w['q'], atol=1e-6, rtol=0)
                  and answer['converged'] and np.allclose(answer['q'], move['q'], atol=1.e-9, rtol=0),
                  'wrong optical advance')
            closures += 1
            pending = None
    check(not checks and (data['state'] != 'DONE' or
          (closures == data['closures'] and pending is None)), 'unaccounted optical closure')
    return changed


def evaluate_work(folder, data, work, fk):
    rows = []
    for name, w in work.items():
        m = data['captures'][name]
        side = data['scoring_sidecars'][name]
        with file_for(folder, name, side, True) as s:
            check(s['frame_sha256'].item() == m['sha256'] and s['tick'].item() == m['tick']
                  and s['closed'].item() == m['closed'] and np.array_equal(s['q'], w['q']), 'unbound geometry')
            nodes, tcp = s['nodes_world'], s['tcp_world']
            check(nodes.shape == (14, 24, 3) and np.isfinite(nodes).all() and
                  np.linalg.norm(fk.pose(w['q'])[:, 3]-tcp) <= .000010, 'scoring geometry or FK')
            if m['work_prefix'] < 6:
                continue
            row = dict(image=name, sha256=m['sha256'], side_sha256=side['sha256'], prefix=m['work_prefix'],
                       closed=m['closed'], valid=w['valid'])
            if w['valid']:
                center, axis = nodes[10, 11:13].mean(0), w['axis']
                bank = float(1000*(w['limit']-center)@axis)
                tip = float(1000*(tcp-w['tip'])@axis)
                delta = 1000*w['delta']
                raw = bank+tip
                actual = float(1000*(w['estimate']-(center-tcp))@axis)
                check(abs(actual-(raw-delta*int(m['applied']))) < 1e-9, 'error decomposition')
                row.update(bank_mm=bank, tip_mm=tip, raw_mm=raw, pixel_mm=delta,
                           candidate_mm=raw-delta, active_mm=actual)
            rows.append(row)
    return rows

def score(folder, reg, pin, expected):
    plan = reg['plan']
    data = load(verify(folder/'run.json', expected))
    name = folder.name
    check(data['slot'] == name and data['case'] == 'nominal' and data['registration_sha256'] == pin
          and data['input'] == plan['cases'][name] and data['mode'] == plan['mode'] and not data['error']
          and data['controller_sha256'] == load(parent.term.REF/'run.json')['controller_sha256'],
          'unregistered input or incomplete trial')
    fk = model()
    work, reviews = replay(folder, data, fk)
    changed = verify_moves(data, work, fk)
    rows = evaluate_work(folder, data, work, fk)
    baseline = base.DamageBaseline(load(verify(folder/'uncut.json', data['uncut_sha256'])))
    edges = load(verify(folder/'final.json', data['final_sha256']))
    final = baseline.score(edges)
    target, agree, safe, progress = False, True, True, []
    for key, rec in reviews.items():
        m = data['captures'][key]
        with file_for(folder, key, data['review_sidecars'][key], True) as side:
            check(side['frame_sha256'].item() == m['sha256'] and side['tick'].item() == m['tick']
                  and side['closures'].item() == m['closures'] and side['closed'].item()
                  and np.array_equal(side['q'], m['q']), 'unbound review geometry')
            state = baseline.score(side['edges'])
            agree &= rec['prefix'] in (None, state['prefix_rows'])
            safe &= base.within_envelope(state, 9)
            progress.append(rec['prefix'])
            if rec['verdict'] == 'TARGET' and rec['prefix'] == 9 and not m['alternate']:
                tail = data['moves'][m['moves']:]
                target = (len(tail) == 1 and tail[0]['closed'] and tail[0]['accepted'] and data['closed']
                          and data['ready'] and np.array_equal(side['edges'], edges)
                          and key == list(data['captures'])[-1] and m['closures'] == data['closures']
                          and all(np.allclose(q, data['ready_q'], atol=1e-6, rtol=0)
                                  for q in (data['q'], tail[0]['q'])))
    truth = data['truth']
    isolated = (set(truth) <= {'retractor_planning', 'grasp_signal_and_safety_monitor',
                               'tension_until_m6', 'scoring'}
                and truth['scoring'] == dict(nodes=len(work), tcp=len(work), tissue_stats=1)
                and all('tcp' not in reads and ('nodes' not in reads or tag == 'tension_until_m6')
                        for tag, reads in truth.items() if tag != 'scoring'))
    complete = (data['state'] == 'DONE' and not any(final['faces'][8]) and all(final[k] == 9 for k in
                ('prefix_rows', 'farthest_row_end', 'farthest_partial_row_end')))
    mechanics = (safe and base.within_envelope(final, 9) and data['tissue']['torn'] == 0
                 and data['closures'] == len(data['tissue']['cut_events']) <= 5 and len(data['rcm']) == 4
                 and all(m['accepted'] for m in data['moves']) and data['dedicated']['exited']
                 and data['dedicated']['ports_free'] and all(s['failures'] == s['collision_blocks'] == 0
                 and s['max_drift_m'] <= .0005 for s in data['rcm']))
    gates = dict(mechanics=bool(mechanics), isolation=isolated, agreement=bool(agree),
                 exact_9=bool(complete), withdrawal=bool(target),
                 optical_limit=bool(rows) and all(r['valid'] and r['active_mm'] <= LIMIT for r in rows),
                 live_feedback=data['mode'] == 'observe' or changed >= 2)
    return dict(name=name, run_sha256=expected, work_yaw_deg=data['input']['work_yaw_deg'], progress=progress,
                state=data['state'], reason=data['reason'], gates=gates, verified=all(gates.values()),
                closures=data['closures'], final_rows=final['prefix_rows'], feedback_checks=changed,
                first_work_sha256=next(iter(data['captures'].values()))['sha256'],
                unknown_reviews=progress.count(None), alternate_reviews=sum(r['alternate'] for r in reviews.values()),
                exposures=len(data['captures']), missing_work=sum(not w['valid'] for w in work.values()),
                late=rows, moves_sha256=run.digest(data['moves']))


def errors(rows, key):
    values = [r[key] for r in rows if r['valid']]
    return dict(n=len(values), max_mm=max(values, default=None), min_mm=min(values, default=None),
                mae_mm=float(np.mean(np.abs(values))) if values else None,
                above=sum(x > LIMIT for x in values), under=sum(x < 0 for x in values))


def summarize(cases, plan):
    check([c['name'] for c in cases] == list(plan['cases']) and
          all(c['verified'] == all(c['gates'].values()) and c['work_yaw_deg'] == plan['cases'][c['name']]['work_yaw_deg']
              for c in cases), 'different trial grid or score')
    late = [r for c in cases for r in c['late']]
    coverage = {}
    for n in (6, 7, 8):
        views = {state: sorted({c['work_yaw_deg'] for c in cases for r in c['late']
                               if r['prefix'] == n and r['valid'] and r['closed'] == closed})
                 for state, closed in [('closed', True), ('open', False)]}
        subset = [r for r in late if r['prefix'] == n]
        coverage[str(n)] = dict(views=views, scheduled=len(subset), baseline=errors(subset, 'raw_mm'),
                                candidate=errors(subset, 'candidate_mm'))
    raw = errors(late, 'raw_mm')
    candidate = errors(late, 'candidate_mm')
    valid = [r for r in late if r['valid']]
    count = sum(c['verified'] for c in cases)
    passed = (all(len(v) >= 2 for group in coverage.values() for v in group['views'].values())
              and all(all(c['gates'][k] for k in ('mechanics', 'isolation', 'agreement')) for c in cases)
              and len(valid) == len(late) and candidate['above'] == 0 and candidate['max_mm'] < raw['max_mm'])
    if plan['mode'] == 'control':
        passed &= count == len(cases)
    return dict(scheduled=len(cases), verified=count, qualified=bool(passed), by_prefix=coverage,
                baseline=raw, candidate=candidate, late_missing=len(late)-len(valid),
                bank_only_above=sum(r['bank_mm']-r['pixel_mm'] > LIMIT for r in valid),
                repeated_images=len(valid)-len({r['sha256'] for r in valid}))


def audit(root, spec):
    reg = run.registration(spec)
    pin = base.sha256(root/'registration.json')
    plan = reg['plan']
    hashes = load(root/'outcomes.json')
    check(pin == run.digest(reg) and list(hashes) == list(plan['cases']) and
          set(hashes) == {d.name for d in root.iterdir() if d.is_dir()}, 'registration or schedule drift')
    cases = [score(root/n, reg, pin, h) for n, h in hashes.items()]
    if plan['mode'] == 'control':
        previous = load(run.ROOT/'validation/task'/plan['previous']/'summary.json')
        if plan['phase'] == '2.17':
            refs = {r['name']: r for r in previous['cases']}
            for row in cases:
                old = refs[row['name']]
                check(old['first_work_sha256'] == row['first_work_sha256'], 'unmatched first work image')
                row['identical_moves'] = row['moves_sha256'] == old['moves_sha256']
        else:
            development = previous['cases']+load(run.RESULT)['cases']
            used = {r['sha256'] for trial in development for r in trial['late']}
            check(not used.intersection(r['sha256'] for trial in cases for r in trial['late']),
                  'development frame in holdout')
    return dict(id=plan['id'], batch_sha256=pin, sources=reg['sources'], **summarize(cases, plan), cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--spec', type=Path, default=run.SPEC)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.spec.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, result)
    print({k: result[k] for k in ('scheduled', 'verified', 'baseline', 'candidate', 'qualified')})
    print([(c['name'], c['progress'], c['reason']) for c in result['cases']])
    raise SystemExit(0 if result['qualified'] else 1)
