"""Reconstruct the second camera command and both native closure events."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_five_rows as run
from run_phase3_five_rows import align, base, check, optics
from run_phase3_second_preview import trial
from phase3_series_alignment import blade, first, camera
from verify_phase3_second_preview import audit


def event_replay(folder, data, r, fk, runtime, initial, final):
    events = r['tissue']['cut_events']
    archives = [k for k, m in data['captures'].items() if not m['closed']]
    reviews = [k for k in data['review_sidecars'] if k != '002_review']
    check(len(events) == data['closures'] <= 4 and len(archives) in (len(events), len(events)+1),
          'unexpected closure count')
    edges = initial
    result = []
    for i, event in enumerate(events):
        name = archives[i]
        with camera.file_for(folder, name, data['scoring_sidecars'][name], True) as s:
            check(s['frame_sha256'].item() == data['captures'][name]['sha256']
                  and event['t'] == s['simulation_time_s'].item() and not s['closed'].item()
                  and (event['arm'], event['from_angle'], event['to_angle']) == ('psm2', .5, 0),
                  'unbound cut event')
            proposed = blade.sweep(runtime, fk, fk.pose(s['q']), s['nodes_world'], edges)
        if i < len(reviews):
            key = reviews[i]
            with camera.file_for(folder, key, data['review_sidecars'][key], True) as s:
                check(s['closures'].item() == i+1 and s['closed'].item() and
                      np.array_equal(proposed, s['edges']), 'native replay differs at review')
        result.append(dict(frame=name, target=3+2*i, newly_lost=int(np.sum(np.asarray(edges) != proposed)),
                           exact=blade.exact(proposed, 3+2*i)))
        edges = proposed
    check(np.array_equal(edges, final), 'damage after last event')
    return result


def second_command(folder, data, batch, fk):
    closed, opened = '008_work', '009_work'
    m = data['captures'][closed]
    check(m['work_prefix'] == 3 and m['closed'] and data['clearances'][2]['tick'] == m['tick'],
          'wrong second approach')
    with camera.file_for(folder, closed, m) as f:
        amount = align.amount_from_frame(f, fk, 3, data['clearances'][2]['allowed_m'])
        goal, info = align.plan(f, fk, np.asarray(data['tool_limits']), 3, amount, *batch['selected'])
    check(np.allclose(goal, data['moves'][m['moves']]['q'], atol=1e-9, rtol=0)
          and np.allclose(goal, batch['second_targets'][folder.name], atol=1e-9, rtol=0), 'second IK')
    with camera.file_for(folder, opened, data['captures'][opened]) as f:
        guard = run.fresh(f, fk, 3)
        check(np.allclose(goal, f['q'], atol=1e-6, rtol=0) and guard == data['open_guards'][opened],
              'second open recheck')
    return guard


def score(folder, batch, ref, fk, runtime):
    r = base.load(folder/'result.json')
    data = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    check(r['batch_sha256'] == data['registration_sha256'] == optics.digest(batch)
          and r['dedicated']['exited'] and r['dedicated']['ports_free'], 'unbound acquisition')
    initial = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    edges = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    baseline = base.DamageBaseline(initial)
    with patch.object(camera, 'receipt', run.receipt):
        work, reviews = camera.replay(folder, data, fk)
    check(first.preview.rebuild(folder, dict(data, clearances=data['clearances'][:2]), fk, work) == ref['views']
          and data['matched_preview'] == ref['run_sha256']
          and optics.digest(data['moves'][:3]) == ref['moves_sha256']
          and all(data['captures'][k]['sha256'] == v for k, v in ref['frames'].items()), 'first preview')
    camera.evaluate_work(folder, data, work, fk)
    flags, progress = audit.review(folder, data, reviews, baseline, edges)
    history = audit.supports(folder, r, data, batch, baseline.score(edges))
    events = event_replay(folder, data, r, fk, runtime, initial, edges)
    row = dict(name=folder.name, result_sha256=base.sha256(folder/'result.json'), run_sha256=r['run_sha256'],
               outcome=r['outcome'], reason=r.get('error'), events=events, progress=progress, support=history,
               damage=blade.describe(edges, baseline), confirmed=False, qualified=False)
    if data.get('open_guards'):
        row['guard'] = second_command(folder, data, batch, fk)
    if len(events) == 2 and len(reviews) == 3:
        k = list(reviews)[-1]
        with camera.file_for(folder, k, data['captures'][k]) as f:
            optical = run.evaluate(f['rgb'], f['depth'], float(f['far']), 5)
            row['states'] = optical['states']
            row['reasons'] = [rec['reason'] for rec in optical['rows']]
        row['confirmed'] = bool(flags['agreement'] and not flags['withdrawal'] and progress == [0, 3, 5]
                                and all(e['exact'] for e in events) and row['guard']['room_mm'] >= 0
                                and row['guard']['blade_deg'] <= 5. and not r['tissue']['torn']
                                and audit.isolated(data, len(work), 2) and len(r['rcm']) == 4
                                and all(a['max_drift_m'] <= .0005 and not a['collision_blocks']
                                        and not a['failures'] for a in r['rcm']))
    if row['confirmed'] and r.get('error') == run.STOP:
        k = list(data['captures'])[-1]
        camera.verify_moves(dict(data, clearances=data['clearances'][4:]), work, fk)
        with camera.file_for(folder, k, data['scoring_sidecars'][k], True) as s:
            predicted = blade.sweep(runtime, fk, fk.pose(s['q']), s['nodes_world'], edges)
        row.update(predicted=blade.describe(predicted, baseline), qualified=blade.exact(predicted, 7))
    return row


def verify(root):
    batch, refs = run.registration()
    check(base.sha256(root/'registration.json') == optics.digest(batch)
          and set(base.load(root/'outcomes.json')) == set(batch['cases']), 'missing trials')
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    rows = []
    with trial.calibration(batch['center_m']):
        for name in batch['cases']:
            ref = next(r for r in refs if r['name'] == name)
            rows.append(score(root/name, batch, ref, fk, runtime))
            print(name, rows[-1]['reason'], rows[-1]['confirmed'], rows[-1]['qualified'], flush=True)
    return dict(id=batch['stage'], protocol=batch['five'], registration_sha256=optics.digest(batch),
                sources=batch['five_sources'], verifier_sha256=base.sha256(Path(__file__)),
                cases=rows, confirmed=sum(x['confirmed'] for x in rows), qualified=sum(x['qualified'] for x in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root))
