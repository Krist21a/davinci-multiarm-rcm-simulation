"""Reapply the second-bite auditor with the registered transverse reader."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_five_rows_v2 as run
import verify_phase3_five_rows as prior
from run_phase3_five_rows_v2 import base, five, wall


def replay(folder, data, r, fk, runtime, initial, final):
    try:
        return strict(folder, data, r, fk, runtime, initial, final)
    except ValueError as exc:
        # A marginal last diagonal was predicted by the calibrated FK but
        # remained intact in the simulator. Preserve both tables as a failure.
        if str(exc) != 'native replay differs at review' or r.get('error') != 'second optical review refused':
            raise
    review = '010_review'
    with prior.camera.file_for(folder, review, data['review_sidecars'][review], True) as s:
        prior.check(np.array_equal(s['edges'], final) and not prior.blade.exact(final, 5), 'invalid rejection')
    with prior.camera.file_for(folder, '006_review', data['review_sidecars']['006_review'], True) as s:
        edges = s['edges']
    first = strict(folder, dict(data, closures=1), dict(r, tissue=dict(
        cut_events=r['tissue']['cut_events'][:1])), fk, runtime, initial, edges)
    with prior.camera.file_for(folder, '009_work', data['scoring_sidecars']['009_work'], True) as s:
        prior.check(s['frame_sha256'].item() == data['captures']['009_work']['sha256']
                    and s['simulation_time_s'].item() == r['tissue']['cut_events'][1]['t'], 'different event')
        predicted = prior.blade.sweep(runtime, fk, fk.pose(s['q']), s['nodes_world'], edges)
    mismatches = [list(map(int, a[:2])) for a, b in zip(predicted.reshape(-1, 3),
                  np.asarray(final).reshape(-1, 3), strict=True) if a[2] != b[2]]
    prior.check(mismatches and prior.blade.exact(predicted, 5), 'wrong mismatch')
    return first+[dict(frame='009_work', target=5, exact=False, fk_disagreement=mismatches,
                       newly_lost=int(np.sum(edges != final)))]


strict = prior.event_replay


def verify(root):
    batch = run.registration()
    with patch.object(five, 'registration', return_value=batch), patch.object(five, 'evaluate', wall.evaluate), \
            patch.object(prior, 'event_replay', replay):
        result = prior.verify(root)
    result['v2_verifier_sha256'] = base.sha256(Path(__file__))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root))
