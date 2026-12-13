"""Verify primary terminal evidence, bounded feedback, native cutting and release."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_closed_loop as run
import verify_phase3_controlled as prior
from run_phase3_closed_loop import base, check, control, optics, terminal


def permit(folder, data, result, row):
    key = list(data['captures'])[-1]
    last = data['captures'][key]
    rec = data['receipts'].get(key)
    if not rec or rec['verdict'] != 'TARGET':
        check('permit_sha256' not in data and not row['gates']['withdrawal'] and
              'ready' not in result['checkpoints'], 'withdrawal without fresh primary evidence')
        return None
    history = dict(data, moves=data['moves'][:last['moves']])
    check(run.fresh(history, key) and data['permit_sha256'] == last['sha256']
          and rec == dict(prior=7, verdict='TARGET', prefix=9, alternate=False), 'stale permit')
    if not row['verified']:
        return None
    marks = result['checkpoints']
    check(list(marks)[-6:] == ['ready']+['release_'+str(i) for i in range(5)]
          and data['ready'] and data['closed'] and len(data['moves']) == last['moves']+1,
          'missing release sequence')
    times = [marks['hold_4']['t'], marks['ready']['t']]+[marks['release_'+str(i)]['t'] for i in range(5)]
    check(np.isfinite(times).all() and times[0] < times[1] and all(a <= b for a, b in zip(times, times[1:])),
          'out of order release')
    with terminal.camera.file_for(folder, key, last) as f:
        reader = control.crease
        with patch.object(reader.wall, 'transverse', reader.paths.spanning_path), \
                patch.object(reader.split.diagnosis, 'fit', reader.fit):
            evidence = reader.wall.evaluate(f['rgb'], f['depth'], float(f['far']), 9)
    check(evidence['states'] == ['OPEN']*9+['INTACT']*2 and evidence['continuous'] and evidence['candidate'],
          'missing nine-row certificate')
    return dict(sha256=last['sha256'], image=key, states=evidence['states'], continuous=evidence['continuous'],
                ready_t=times[1], release_t=times[2:], release_counts=[marks['release_'+str(i)]['counts']
                for i in range(5)], max_rcm_mm=1000*max(a['max_drift_m'] for a in result['rcm']))


def verify(root, path):
    batch = run.registration(path)
    with patch.object(control, 'registration', return_value=batch), \
            patch.object(terminal.align, 'plan', terminal.plan):
        doc = prior.verify(root, path)
    for row in doc['cases']:
        folder = root/row['mode']/row['name']
        d = base.load(optics.verify(folder/'run.json', row['run_sha256']))
        r = base.load(optics.verify(folder/'result.json', row['result_sha256']))
        row['completion'] = permit(folder, d, r, row)
        check(not row['verified'] or row['completion'] is not None, 'missing completion evidence')
    doc['loop_verifier_sha256'] = base.sha256(Path(__file__))
    doc['passed'] = doc['passed'] and all(c['completion'] is not None for c in doc['cases'])
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root, args.protocol))
