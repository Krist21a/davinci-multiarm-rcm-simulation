"""Independently replay shadow optics, native sweep, end topology and the original stop."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_shadow_cut as run
from run_phase3_shadow_cut import base, check, native, optics, preview, trial
import verify_phase3_marker_first_cut as first
from seam_damage_v2 import exact_endpoint

STEPS = preview.STEPS+['006_review']


def stopped(data, result):
    """An original UNKNOWN refusal is an observed stop, never an accepted receipt."""
    if (list(data['captures']) != STEPS or list(data['receipts']) != ['002_review', '006_review']
            or not data['closed'] or data['ready'] or data['closures'] != 1):
        return False
    receipt = data['receipts']['006_review']
    valid = first.stopped_at_receipt(data) and result['outcome'] == 'completed' and result['passed']
    refused = (receipt == dict(prior=0, verdict='UNKNOWN', prefix=None, alternate=False)
               and data['state'] == 'FAILED' and not result['passed'] and result['outcome'] == 'rejected'
               and result.get('error') == data['reason'] == 'first optical review refused')
    moves, meta = data['moves'], data['captures']['006_review']
    return bool((valid or refused) and meta['moves'] == len(moves) == 5 and meta['closures'] == 1
                and [m['closed'] for m in moves] == [True, True, False, True, True]
                and all(m['accepted'] for m in moves)
                and all(np.allclose(moves[i]['q'], moves[4-i]['q'], atol=1e-6, rtol=0) for i in (0, 1))
                and np.allclose(data['q'], data['entrance_q'], atol=1e-6, rtol=0))


def replay(folder, data, phase, baseline, final):
    m = data['captures'][phase]
    logged = data['wall_observations'][phase]
    with preview.camera.file_for(folder, phase, m) as image:
        # First reproduce the live shadow observation from sensor data alone.
        rgb, depth, far = image['rgb'], image['depth'], float(image['far'])
        wall, _ = native.classify(rgb, depth, far, False)
    check(logged == dict(frame_sha256=m['sha256'], wall=wall), 'shadow replay drift')
    post = phase == '006_review'
    with preview.camera.file_for(folder, phase, data['review_sidecars'][phase], True) as snap:
        check(snap['frame_sha256'].item() == m['sha256'] and snap['closed'].item()
              and snap['closures'].item() == int(post) and not m['alternate']
              and np.array_equal(snap['q'], m['q']), 'unbound primary exposure')
        edges = snap['edges']
    truth = baseline.score(edges)
    expected = [('OPEN', 'PARTIAL', 'INTACT')[sum(f)] for f in truth['faces'][:5]]
    exact = first.exact_edges(edges) and exact_endpoint(truth, 3)
    stable = (np.array_equal(edges, final) and np.array_equal(m['q'], data['q'])
              if post else truth['newly_dead_edges'] == 0)
    ablations = {}
    if post and exact:
        again, ablations = native.classify(rgb, depth, far, True)
        check(wall == again, 'inconsistent control replay')
    decision = wall['candidate'] == exact
    checks = dict(stable=bool(stable), rows=wall['states'] == expected,
                  topology=bool(exact == post), decision=bool(decision),
                  ablations=len(ablations) == (3 if post else 0)
                  and not any(x['candidate'] for x in ablations.values()))
    return dict(frame_sha256=m['sha256'], original=data['receipts'][phase], wall=wall,
                expected=expected, exact=bool(exact), checks=checks, ablations=ablations,
                verified=all(checks.values()))


def score(folder, batch, ref, fk, runtime):
    row = first.score(folder, batch, ref, fk, runtime)
    result = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    data = base.load(optics.verify(folder/'run.json', row['run_sha256']))
    baseline = base.DamageBaseline(base.load(optics.verify(folder/'uncut.json', data['uncut_sha256'])))
    final = base.load(optics.verify(folder/'final.json', result['final_sha256']))
    events = result['tissue']['cut_events']
    gate = row['gates']
    history = row['support']
    gates = dict(rehearsal=gate['matched'] and gate['optical'],
                 cut=gate['six_only'] and gate['native_replay'] and len(events) == 1
                 and events[0]['arm'] == 'psm2' and events[0]['from_angle'] == .5
                 and events[0]['to_angle'] == 0 and not row['off_centre'],
                 grip=gate['support'] and history['steps'] == 294 and min(history['retained'].values()) >= 3
                 and min(history['min_deep_nodes'].values()) >= 2, stop=stopped(data, result))
    observations = {}
    for phase in ('002_review', '006_review'):
        if phase not in data.get('wall_observations', {}):
            continue
        if 'error' in data['wall_observations'][phase]:
            observations[phase] = dict(verified=False, error=data['wall_observations'][phase]['error'])
        else:
            observations[phase] = replay(folder, data, phase, baseline, final)
    gates['shadow'] = len(observations) == 2 and all(x['verified'] for x in observations.values())
    return dict(name=folder.name, status=result['outcome'], original_verified=row['verified'],
                first=row, observations=observations, gates=gates, shadow_passed=all(gates.values()))


def totals(cases):
    observations = [obs for r in cases for obs in r.get('observations', {}).values() if 'wall' in obs]
    accepts = [obs for obs in observations if obs['wall']['candidate']]
    return dict(scheduled=len(cases), executed=sum(r.get('first', {}).get('closures', 0) for r in cases),
                reviewed=len(observations), positive=sum(x['exact'] for x in observations),
                true_accepts=sum(x['exact'] for x in accepts), false_accepts=sum(not x['exact'] for x in accepts),
                ablations_refused=sum(not a['candidate'] for x in observations for a in x['ablations'].values()),
                original_verified=sum(c['original_verified'] for c in cases),
                shadow_verified=sum(c['shadow_passed'] for c in cases),
                shadow_passed=len(cases) == 5 and all(c['shadow_passed'] for c in cases))


def verify(root):
    batch, refs = run.registration()
    outcomes = base.load(root/'outcomes.json')
    pin = base.sha256(root/'registration.json')
    check(pin == optics.digest(batch) and set(outcomes) == set(batch['cases']), 'incomplete bite batch')
    check(base.sha256(first.sweep.TISSUE) == base.load(first.sweep.SPEC)['tissue_sha256'], 'Lua drift')
    fk, runtime = preview.camera.model(), first.sweep.LuaRuntime()
    by_name = {row['name']: row for row in refs}
    cases = []
    with trial.calibration(batch['center_m']):
        for name in batch['schedule']:
            if name not in by_name:
                row = dict(name=name, status='rehearsal_refused', shadow_passed=False, original_verified=False)
            else:
                check(base.load(root/name/'result.json')['outcome'] == outcomes[name], 'outcome mismatch')
                row = score(root/name, batch, by_name[name], fk, runtime)
            print(name, row['status'], row.get('gates'), flush=True)
            cases.append(row)
    return dict(id=batch['stage'], registration_sha256=pin, sources=batch['cut_sources'],
                controller_authorized=False, cases=cases, **totals(cases))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, report)
    print('shadow', report['shadow_verified'], 'original', report['original_verified'], '/', report['scheduled'])
