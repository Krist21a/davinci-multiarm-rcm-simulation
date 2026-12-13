"""Rehearsal gate. Preserve all five scheduled slots including optical refusals."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_shadow_preview as run
from run_phase3_shadow_preview import base, check, optics, preview, trial


def eligible(row, preload):
    support = row['support']
    return bool(row['preview_qualified'] and row['stopped'] and row['optical']
                and row['primary_agreement'] and not row['closures'] and not row['off_centre']
                and row['progress'] == [0] and row['reason'] == trial.STOP
                and list(row['frames']) == preview.STEPS and not row['final']['newly_dead_edges']
                and support['preload_sha256'] == preload and not support['triggers']
                and min(support['min_deep_nodes'].values()) >= 2
                and min(support['retained'].values()) >= 3
                and row['views']['open']['room_mm'] >= 0 and row['views']['open']['blade_deg'] <= 5.)


def verify(root):
    batch = run.registration()
    pin = base.sha256(root/'registration.json')
    outcomes = base.load(root/'outcomes.json')
    check(pin == optics.digest(batch) and set(outcomes) == set(batch['cases']), 'incomplete rehearsal')
    rows = []
    with trial.calibration(batch['center_m']):
        fk = preview.camera.model()
        for name in batch['cases']:
            folder = root/name
            report = base.load(folder/'result.json')
            check(report['outcome'] == outcomes[name] == 'rejected', 'unplanned rehearsal outcome')
            row = preview.score(folder, batch, fk)
            row['eligible'] = eligible(row, batch['joint']['preload_sha256'][name])
            rows.append(row)
            print(name, row['eligible'], row['reason'], flush=True)
    return dict(id=batch['stage'], registration_sha256=pin, sources=batch['shadow_sources'],
                center_m=batch['center_m'], scheduled=len(rows), qualified=sum(r['eligible'] for r in rows),
                cases=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, result)
    print('eligible rehearsals', result['qualified'], '/', result['scheduled'])
