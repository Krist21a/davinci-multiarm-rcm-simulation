"""Replay the first bite and test the unexecuted second closure in production Lua."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_second_preview as run
from run_phase3_second_preview import base, check, gate, optics, trial
import verify_phase3_marker_first_cut as first
from verify_phase3_marker_first_cut import audit, camera
import phase3_sequence_sweep as blade


def score(folder, batch, ref, fk, runtime):
    r = base.load(folder/'result.json')
    data = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    check(data['registration_sha256'] == r['batch_sha256'] == optics.digest(batch)
          and r['dedicated']['exited'] and r['dedicated']['ports_free'], 'binding')
    before = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    final = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    state = base.DamageBaseline(before)
    check(data['closures'] == len(r['tissue']['cut_events']) == 1 and blade.exact(final, 3)
          and not r['tissue']['torn'] and len(r['rcm']) == 4 and all(
              not a['failures'] and not a['collision_blocks'] and a['max_drift_m'] <= .0005 for a in r['rcm']),
          'not an intact three-row hold')
    with patch.object(camera, 'receipt', gate.receipt):
        work, reviews = camera.replay(folder, data, fk)
    camera.evaluate_work(folder, data, work, fk)
    check(data['matched_preview'] == ref['run_sha256']
          and optics.digest(data['moves'][:3]) == ref['moves_sha256']
          and all(data['captures'][k]['sha256'] == pin for k, pin in ref['frames'].items()),
          'first rehearsal drift')
    front = dict(data, clearances=data['clearances'][:2])
    check(first.preview.rebuild(folder, front, fk, work) == ref['views'], 'first pose')
    evidence, progress = audit.review(folder, data, reviews, state, final)
    check(evidence['agreement'] and progress == [0, 3] and not evidence['withdrawal']
          and audit.isolated(data, len(work), 1), 'wrong receipt')
    support = audit.supports(folder, r, data, batch, state.score(final))
    with camera.file_for(folder, '005_work', data['scoring_sidecars']['005_work'], True) as s:
        check(np.array_equal(blade.sweep(runtime, fk, fk.pose(s['q']), s['nodes_world'], before), final),
              'first blade replay drift')
    key = list(data['captures'])[-1]
    row = dict(name=folder.name, outcome=r['outcome'], reason=r.get('error'), support=support,
               first=progress, run_sha256=r['run_sha256'], result_sha256=base.sha256(folder/'result.json'),
               last=key, qualified=False)
    if data['captures'][key]['closed'] or key not in work:
        return row
    with camera.file_for(folder, key, data['scoring_sidecars'][key], True) as s:
        predicted = blade.sweep(runtime, fk, fk.pose(s['q']), s['nodes_world'], final)
    row.update(predicted=blade.describe(predicted, state), exact_five=blade.exact(predicted, 5))
    if r.get('error') == run.STOP and work[key]['valid']:
        camera.verify_moves(dict(data, clearances=data['clearances'][2:]), work, fk)
        w = work[key]
        row.update(open_sha256=data['captures'][key]['sha256'], room_mm=data['clearances'][-1]['room_m']*1000,
                   move_sha256=optics.digest(data['moves']))
        row['qualified'] = row['exact_five'] and row['room_mm'] >= 0 and not data['closed']
    return row


def verify(root):
    batch, refs = run.registration()
    check(base.sha256(root/'registration.json') == optics.digest(batch)
          and set(base.load(root/'outcomes.json')) == set(batch['cases']), 'changed batch')
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    rows = []
    with trial.calibration(batch['center_m']):
        for key in batch['cases']:
            ref = next(c for c in refs if c['name'] == key)
            rows.append(score(root/key, batch, ref, fk, runtime))
    return dict(id=batch['stage'], registration_sha256=optics.digest(batch), protocol=batch['study_second'],
                sources=batch['second_sources'], verifier_sha256=base.sha256(Path(__file__)),
                blade_sha256=base.sha256(Path(blade.__file__)), cases=rows,
                qualified=sum(x['qualified'] for x in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    doc = verify(args.root)
    base.write(args.out, doc)
    for row in doc['cases']:
        print(row['name'], row['reason'], row.get('predicted'), row['qualified'])
