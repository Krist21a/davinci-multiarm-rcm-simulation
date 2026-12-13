"""Replay registered optical advances and the complete bilateral trial including release."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_series as run
from run_phase3_series import ROOT, align, base, check, five, optics, preview, wall
import verify_phase3_five_rows as prior
from verify_phase3_five_rows import audit, blade, camera, first

original_moves = camera.verify_moves


def command(move, goal, closed):
    check(move['accepted'] and move['closed'] == closed
          and np.allclose(move['q'], goal, atol=1e-9, rtol=0), 'command differs from reconstruction')


def check_advance(folder, data, work, fk, prefix, before, after, setting):
    caps = data['captures']
    m, n = caps[before], caps[after]
    limits = np.asarray(data['tool_limits'])
    a, b = data['clearances'][prefix-1:prefix+1]
    check(m['work_prefix'] == n['work_prefix'] == prefix and m['closed'] and not n['closed']
          and m['closures'] == n['closures'] == (prefix-1)//2 and m['moves']+1 == n['moves']
          and m['tick']+1 == n['tick'] and m['tick'] == a['tick'] and n['tick'] == b['tick'],
          'advance exposures differ')
    for frame, entry in ((before, a), (after, b)):
        room = first.preview.original_margin(work[frame], fk)
        check(entry['closed'] == caps[frame]['closed'] and camera.close([room, room], [
            entry['room_m'], entry['allowed_m']]), 'different measured guard')
    with camera.file_for(folder, before, m) as f:
        raw = {k: f[k] for k in f.files}
    amount = align.amount_from_frame(raw, fk, prefix, a['allowed_m'])
    goal, info = align.plan(raw, fk, limits, prefix, amount, *setting)
    command(data['moves'][m['moves']], goal, False)
    check(data['advances'][before] == info and np.allclose(goal, work[after]['q'], atol=1e-6, rtol=0),
          'unbound alignment or readback')
    with camera.file_for(folder, after, n) as f:
        guard = five.fresh(f, fk, prefix)
    check(guard == data['open_guards'][after] and guard['target'] == prefix+2
          and guard['room_mm'] >= 0 and guard['blade_deg'] <= 5 and b['room_m'] >= -1e-12, 'unsafe open')
    return guard


def trajectory(folder, data, work, fk, ref, batch, guards):
    check(first.preview.rebuild(folder, dict(data, clearances=data['clearances'][:2]), fk, work) == ref['views']
          and data['matched_preview'] == ref['run_sha256']
          and optics.digest(data['moves'][:3]) == ref['moves_sha256']
          and all(data['captures'][k]['sha256'] == v for k, v in ref['frames'].items()), 'different first rehearsal')
    caps, moves = data['captures'], data['moves']
    checks = {c['tick']: c for c in data['clearances']}
    check(len(checks) == len(data['clearances']), 'repeated check')
    pending = None
    corrected, reviewed, accounted = 0, 0, 0
    trail = []
    advances = []
    for key, m in caps.items():
        if key in data['receipts']:
            if m['closures']:
                check(len(trail) >= 2 and m['closures'] == reviewed+1, 'missing bite history')
                for goal in reversed(trail[:-1]):
                    command(moves[accounted], goal, True)
                    accounted += 1
                trail = [trail[0]]
                reviewed += 1
            check(accounted == m['moves'] and not m['alternate'] and m['closed'], 'different review return')
            continue
        check(m['moves'] == accounted, 'unrecorded movement')
        if accounted:
            check(np.allclose(work[key]['q'], moves[accounted-1]['q'], atol=1e-6, rtol=0), 'work readback')
        entry = checks.pop(m['tick'], None)
        prefix = m['work_prefix']
        if entry is not None:
            check(work[key]['valid'], 'missing optical evidence')
            corrected += int(m['applied'] and work[key]['delta'] > 0)
            if m['closed']:
                pending = key
                if len(moves) > accounted:
                    trail.append(moves[accounted]['q'])
                    accounted += 1
            else:
                check(pending is not None, 'missing advance')
                if str(prefix) in batch['settings']:
                    guards.append(check_advance(folder, data, work, fk, prefix, pending, key,
                                                batch['settings'][str(prefix)]))
                    advances.append(pending)
                    if prefix == 3:
                        command(moves[accounted-1], batch['second_targets'][folder.name], False)
                elif prefix:
                    check(prefix == 2*batch['series']['closures']+1, 'unexpected rehearsal')
                    original_moves(dict(data, clearances=data['clearances'][prefix-1:prefix+1],
                                        state='ALIGN'), work, fk)
                pending = None
        elif len(moves) > accounted and m['closed'] and work[key]['valid']:
            # Recompute all non-cutting forward waypoints, including the late 2 mm approach.
            distance = .005 if not trail else (.002 if prefix >= 6 and len(trail) == 1 else .001)
            with camera.file_for(folder, key, m) as f:
                g, _ = camera.parent.observe(f['rgb'], f['depth'], float(f['focal']), float(f['far']), 0., prefix)
                axis = align.unit(f['cam_R']@g.direction)
                point = f['cam_R']@g.front+f['cam_t']-distance*axis
                answer = camera.parent.v7.ik.solve(fk.pose, f['q'], np.asarray(data['tool_limits']), point,
                             axis, align.unit(f['cam_R']@g.opening), axis_col=2, yaw_col=0)
            check(answer['converged'], 'approach reconstruction failed')
            command(moves[accounted], answer['q'], True)
            trail.append(moves[accounted]['q'])
            accounted += 1
    if data['state'] == 'DONE':
        command(moves[accounted], data['ready_q'], True)
        accounted += 1
        check(reviewed == 4 and len(advances) == 3 and pending is None, 'missing accepted advances')
    check(not checks and accounted == len(moves) and advances == list(data.get('advances', {})),
          'unaccounted motion or planning record')
    return corrected


def release(folder, r, state, edges):
    marks = r['checkpoints']
    names = ['ready']+['release_'+str(i) for i in range(5)]
    if any(name not in marks for name in names):
        return False
    records = [marks[k] for k in names]
    check(all(m['edges'] == state and m['closures'] == 4 and not m['stats']['torn']
              and m['stats']['cut_events'] == r['tissue']['cut_events'] for m in records)
          and all(a['t'] <= b['t'] for a, b in zip(records, records[1:])), 'damage or reordered release')
    check(all(set(m['counts']) == set(audit.ARMS) and not any(m['counts'].values()) for m in records[1:]),
          'residual contact')
    return blade.exact(edges, 9)


def score(folder, batch, ref, fk, runtime):
    guards = []
    def moves(data, work, model):
        return trajectory(folder, data, work, model, ref, batch, guards)
    with patch.object(five, 'evaluate', wall.evaluate), patch.object(camera, 'receipt', five.receipt), \
            patch.object(camera, 'verify_moves', moves):
        row = audit.score(folder, batch, optics.digest(batch), batch['mode'], fk)
    r, d = base.load(folder/'result.json'), base.load(folder/'run.json')
    initial, edges = base.load(folder/'uncut.json'), base.load(folder/'final.json')
    events = prior.event_replay(folder, d, r, fk, runtime, initial, edges)
    count = batch['series']['closures']
    progress = [0]+[3+2*i for i in range(count)]
    flags = row['gates']
    confirmed = (len(events) == count and all(e['exact'] for e in events) and row['progress'] == progress
                 and len(guards) == count-1 and all(flags[k] for k in ('mechanics', 'support', 'isolation', 'agreement'))
                 and min(row['support']['retained'].values()) >= 3)
    row.update(events=events, guards=guards, confirmed=confirmed, qualified=False)
    if count == 4:
        flags.update(series=confirmed, clear=release(folder, r, row['final'], edges))
        row['verified'] = row['qualified'] = bool(row['verified'] and all(flags.values()))
    elif confirmed and r.get('error') == (five.STOP if count == 2 else run.STOP):
        key = list(d['captures'])[-1]
        check(not d['captures'][key]['closed'] and not flags['withdrawal'], 'unbound rehearsal')
        with camera.file_for(folder, key, d['scoring_sidecars'][key], True) as s:
            predicted = blade.sweep(runtime, fk, fk.pose(s['q']), s['nodes_world'], edges)
        row.update(predicted=blade.describe(predicted, base.DamageBaseline(initial)),
                   qualified=blade.exact(predicted, 3+2*count))
    return row


def verify(root, path):
    batch, refs = run.registration(path)
    modes = batch['series']['modes']
    check(base.sha256(root/'registration.json') == optics.digest(batch), 'registration drift')
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    rows = []
    with preview.trial.calibration(batch['center_m']):
        for mode in modes:
            folder = root/mode if len(modes) > 1 else root
            arm = dict(batch, mode=mode)
            outcomes = base.load(folder/'outcomes.json')
            check(base.sha256(folder/'registration.json') == optics.digest(arm)
                  and set(outcomes) == set(batch['cases']), 'missing runs')
            for name in batch['cases']:
                ref = next(r for r in refs if r['name'] == name)
                check(base.load(folder/name/'result.json')['outcome'] == outcomes[name], 'outcome drift')
                row = score(folder/name, arm, ref, fk, runtime)
                print(mode, name, row['progress'], row['reason'], row['confirmed'], row['verified'], flush=True)
                rows.append(row)
    doc = dict(id=batch['stage'], protocol=batch['series'], registration_sha256=optics.digest(batch),
               sources=batch['series_sources'], verifier_sha256=base.sha256(Path(__file__)),
               cases=rows, confirmed=sum(r['confirmed'] for r in rows), verified=sum(r['verified'] for r in rows))
    if len(modes) == 2:
        pairs = [audit.compare(a, b) for a, b in zip(rows[:2], rows[2:], strict=True)]
        doc.update(pairs=pairs, passed=doc['verified'] == 4 and all(p['matched'] and p['triggers'] for p in pairs))
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root, args.protocol))
