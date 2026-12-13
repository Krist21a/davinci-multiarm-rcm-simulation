"""Replay calibrated optics, first blade event, receipt, jaw support and exact stop."""
import argparse
from pathlib import Path

import numpy as np

import verify_phase3_marker_preview as preview
from verify_phase3_marker_preview import audit, base, camera, check, first, optics, trial
import run_phase3_marker_first_cut as run
import phase3_first_sweep as sweep


def exact_edges(edges):
    lost = [sorted((int(a), int(b))) for a, b, alive in np.asarray(edges).reshape(-1, 3) if not alive]
    return sorted(lost) == sorted([k, k+d] for k in (11, 35, 59) for d in (1, 25))


def stopped_at_receipt(data):
    moves, reviews = data['moves'], data['receipts']
    if (list(data['captures']) != preview.STEPS+['006_review'] or len(moves) != 5
            or not data['closed'] or data['ready'] or data['closures'] != 1 or data['state'] != 'READ'):
        return False
    receipt = reviews.get('006_review')
    return bool(receipt == dict(prior=0, verdict='BELOW', prefix=3, alternate=False)
                and data['captures']['006_review']['moves'] == 5
                and data['captures']['006_review']['closures'] == 1
                and all(moves[i]['closed'] and moves[4-i]['closed'] and np.allclose(
                    moves[i]['q'], moves[4-i]['q'], atol=1e-6, rtol=0) for i in (0, 1))
                and np.allclose(data['q'], data['entrance_q'], atol=1e-6, rtol=0))


def score(folder, batch, ref, fk, runtime):
    row = preview.score(folder, batch, fk)
    r = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    d = base.load(optics.verify(folder/'run.json', row['run_sha256']))
    matched = (row['frames'] == ref['frames'] and row['moves_sha256'] == ref['moves_sha256']
               and row['views'] == ref['views'] and row['controller_sha256'] == ref['controller_sha256']
               and row['support']['preload_sha256'] == ref['support']['preload_sha256']
               and d.get('matched_preview') == ref['run_sha256'])
    replayed = stable = False
    initial = base.load(optics.verify(folder/'uncut.json', d['uncut_sha256']))
    edges = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    if row['closures']:
        check(matched and row['closures'] == 1 and len(r['tissue']['cut_events']) == 1,
              'closure without rehearsal or event')
        event = r['tissue']['cut_events'][0]
        with camera.file_for(folder, '005_work', d['scoring_sidecars']['005_work'], True) as image:
            check(image['simulation_time_s'].item() == event['t'] and not image['closed'].item()
                  and image['frame_sha256'].item() == row['frames']['005_work'], 'unbound closure')
            predicted = sweep.sweep(runtime, fk, fk.pose(image['q']), image['nodes_world'], initial)
            replayed = np.array_equal(predicted, edges)
        check(replayed, 'different native blade replay')
        if '006_review' in d['review_sidecars']:
            with camera.file_for(folder, '006_review', d['review_sidecars']['006_review'], True) as review:
                stable = (np.array_equal(review['edges'], edges) and review['closed'].item()
                          and review['closures'].item() == 1 and np.array_equal(review['q'], d['q']))
    exact = bool(exact_edges(edges) and first.cut.exact_endpoint(row['final'], 3))
    if exact:
        audit.tension.parent.check_table(base.DamageBaseline(initial), edges, 3)
    gates = dict(optical=row['optical'], matched=matched, native_replay=bool(replayed),
                 six_only=exact, primary=bool(row['primary_agreement'] and row['progress'] == [0, 3]
                                             and stopped_at_receipt(d) and stable),
                 support=bool(row['support']['windows'] == 5 and not row['support']['triggers']
                              and 'hold_1' in r['checkpoints']))
    return dict(name=row['name'], run_sha256=row['run_sha256'], result_sha256=row['result_sha256'],
                first_only=True, progress=row['progress'], reason=row['reason'], views=row['views'],
                support=row['support'], closures=row['closures'], final=row['final'],
                off_centre=row['off_centre'], gates=gates, verified=bool(r['passed'] and all(gates.values())))


def verify(root):
    batch, refs = run.registration(), run.references()
    outcomes = base.load(root/'outcomes.json')
    check(optics.digest(batch) == base.sha256(root/'registration.json')
          and set(outcomes) == set(batch['cases'])
          and all(outcomes[k] == base.load(root/k/'result.json')['outcome'] for k in outcomes),
          'missing or changed case')
    check(base.sha256(sweep.TISSUE) == base.load(sweep.SPEC)['tissue_sha256'], 'Lua sweep drift')
    fk, runtime = camera.model(), sweep.LuaRuntime()
    with trial.calibration(batch['center_m']):
        cases = [score(root/r['name'], batch, r, fk, runtime) for r in refs['cases']]
    return dict(id=batch['stage'], registration_sha256=optics.digest(batch), verifier_sha256=base.sha256(Path(__file__)),
                scheduled=len(cases), verified=sum(r['verified'] for r in cases), cases=cases)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, result)
    print('verified first cuts', result['verified'], '/', result['scheduled'])
