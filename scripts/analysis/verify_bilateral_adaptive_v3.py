"""Verify a paired aperture pilot and independently score a fresh selected grid."""
import argparse
from pathlib import Path

import numpy as np

import verify_bilateral_adaptive_v2 as replay
from verify_bilateral_adaptive_v2 import original, grid, read, require, runner, sha
import run_bilateral_adaptive_v3 as trial


def select(study, results):
    """Rank only complete trials. A missing treatment invalidates the pilot."""
    treatments = study['treatments']
    by_name = {row['name']: row for row in results}
    require(len(by_name) == len(results) and set(by_name) == {'nominal', *treatments}, 'incomplete pilot')
    require(by_name['nominal']['completed'] and by_name['nominal']['replicated'], 'nominal mismatch')
    ordered = sorted(treatments, key=lambda k: sum(treatments[k].values()))
    return next((name for name in ordered if by_name[name]['completed']), None)


def same_probe(folder, reference):
    """Require identical material, poses and probe commands up to first correction."""
    for a in original.ARMS:
        for stage in ('entry', 'candidate_0'):
            path = f'{a}_{stage}.npz'
            require(sha(folder/path) == sha(reference/path), 'different initial placement')
    with np.load(folder/'setup.npz', allow_pickle=False) as new, \
            np.load(reference/'setup.npz', allow_pickle=False) as ref:
        # Two rejected probe steps plus both undo steps precede the correction.
        for k in ('nodes', 'tcp'):
            require(len(new[k]) >= 4 and np.array_equal(new[k][:4], ref[k][:4]), 'different probe or unload')


def cases(root, ref, reg, baseline):
    require(read(root/'registration.json') == reg, 'incorrect registration')
    outcomes = read(root/'outcomes.json')
    slots = reg['slots']
    require(set(outcomes) == set(slots) == {p.name for p in root.iterdir() if p.is_dir()}, 'incomplete collection')
    results = []
    for name, slot in slots.items():
        folder = root/name
        require(read(folder/'result.json')['outcome'] == outcomes[name], 'outcome mismatch')
        source = slot['source']
        batch = trial.slot_batch(reg, name)
        row = replay.score(folder, batch, baseline[source])
        row.update(source=source, setting=slot['setting'])
        if source == reg['study']['source_case']:
            same_probe(folder, ref/source)
            row['matched_probe'] = True
        results.append(row)
    return results


def verify(root, first, second, pilot=None):
    require(len({p.resolve() for p in (root, first, second, pilot) if p}) == (4 if pilot else 3),
            'use separate raw batches')
    control = replay.verify(second, first)
    by_name = {r['name']: r for r in control['cases']}
    baseline = {r['name']: r for r in read(runner.PARENT)['cases']}
    registration = trial.manifest()
    study = registration['study']
    case = study['source_case']
    ref = by_name[case]
    require(not ref['completed'] and ref.get('rejection') == 'stale target at closure'
            and ref['aim'][-1]['stale'] and sum(r['completed'] for r in by_name.values()) == 11,
            'not the registered second-screen comparison')
    screening = pilot if pilot else root
    rows = cases(screening, second, registration, baseline)
    selected = select(study, rows)
    comparison = dict(selected=selected, pilot_completed=sum(r['completed'] for r in rows if r['setting']),
                      pilot_tested=len(study['treatments']), nominal_replicated=rows[0]['replicated'],
                      control_result_sha256=ref['result_sha256'], control_drift_mm=ref['aim'][-1]['drift_mm'])
    if pilot:
        require(selected is not None, 'no eligible setting')
        winner = next(r for r in rows if r['name'] == selected)
        rows = cases(root, second, trial.manifest(selected), baseline)
        comparison.update(original.compare(rows))
        same = sum(by_name[r['name']]['completed'] and by_name[r['name']]['support_sha256'] == r['support_sha256']
                   for r in rows)
        match = next(r for r in rows if r['name'] == case)['support_sha256'] == winner['support_sha256']
        comparison.update(identical_to_second=same, pilot_reproduced=match)
        comparison['target_met'] &= same == 11 and match
    return dict(id=study['id'] if pilot else study['id']+'_pilot', evidence_verified=True,
                comparison=comparison, counts=grid.counts(rows), cases=rows,
                batch_sha256=sha(root/'registration.json'), pilot_sha256=sha(screening/'registration.json'),
                second_batch_sha256=control['batch_sha256'], verifier_sha256=sha(Path(__file__)),
                parent_verifier_sha256=control['verifier_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, help='required only when scoring the selected full grid')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    replay.save(verify(args.root, args.first, args.second, args.pilot), args.out, args.csv)
