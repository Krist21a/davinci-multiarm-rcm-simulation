"""Check actual native first bites, independent optical replay and paired refusals at the entrance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_first_confirmation as run
from run_phase3_first_confirmation import base, check, gate, optics, replay, trial
import verify_phase3_shadow_cut as prior
from verify_phase3_shadow_cut import first

camera = first.camera


def terminal(data, r, arm):
    rec = data.get('first_review')
    if not rec or not prior.stopped(data, r):
        return False
    context = dict(data, receipts={'002_review': data['receipts']['002_review']})
    if not gate.returned(context, '006_review', data['closures'], False):
        return False
    expected = gate.CONFIRMED if arm == 'clear' else gate.REFUSED
    verdict, prefix = expected
    return (rec == dict(frame_sha256=data['captures']['006_review']['sha256'],
                        verdict=verdict, prefix=prefix, command_permitted=False)
            and data['receipts']['006_review'] == dict(prior=0, verdict=verdict, prefix=prefix, alternate=False)
            and r['passed'] == (arm == 'clear')
            and ('tip_exposure' in data) == (arm == 'tip'))


def score(folder, batch, ref, previous, outcome, fk, runtime):
    arm = batch['arm']
    with patch.object(camera, 'receipt', gate.receipt):
        result = first.score(folder, batch, ref, fk, runtime)
    r = base.load(optics.verify(folder/'result.json', result['result_sha256']))
    d = base.load(optics.verify(folder/'run.json', result['run_sha256']))
    check(outcome == r['outcome'] and folder.name == ref['name'] == previous['name'], 'unbound outcome')
    proof = result['gates']
    history = result['support']
    cut = r['tissue']['cut_events']
    positive = arm == 'clear'
    meta = d['captures']['006_review']
    with camera.file_for(folder, '006_review', meta) as f:
        rgb, z, far = f['rgb'], f['depth'], float(f['far'])
        pose = optics.digest([f[key].tolist() for key in ('cam_R', 'cam_t', 'q', 'far', 'focal')])
    with camera.file_for(folder, '006_review', d['review_sidecars']['006_review'], True) as s:
        stamp = float(s['stamp'])
        stable = np.array_equal(s['edges'], base.load(optics.verify(folder/'final.json', r['final_sha256'])))
    original = gate.original(SimpleNamespace(rgb=rgb, depth=z, far=far), 0, 0.)
    wall, ablations = gate.native.classify(rgb, z, far, positive)
    prior_frame = previous['observations']['006_review']
    checks = dict(
        terminal=terminal(d, r, arm) and result['verified'] == positive and proof['primary'] == positive,
        rehearsal=proof['optical'] and proof['matched'],
        support=proof['support'] and history['steps'] == 294 and min(history['min_deep_nodes'].values()) >= 2
                and min(history['retained'].values()) >= 3 and not history['triggers'],
        structure=bool(proof['native_replay'] and proof['six_only'] and not result['off_centre'] and stable
                       and len(cut) == result['closures'] == 1 and cut[0]['arm'] == 'psm2'
                       and cut[0]['from_angle'] == .5 and cut[0]['to_angle'] == 0),
        exposure=stamp == r['tracking'][-1]['time_s'] and
                 (meta['sha256'] == prior_frame['frame_sha256'] if positive else
                  d.get('tip_exposure') == dict(tick=6, stamp=stamp)),
        optics=wall['candidate'] == positive and (not positive or wall['states'] == prior_frame['expected'])
               and result['progress'] == [0, 3 if positive else None]
               and len(ablations) == (3 if positive else 0) and not any(x['candidate'] for x in ablations.values()))
    return dict(arm=arm, outcome=outcome, first=result, support_sha256=r['support_sha256'],
                final_sha256=r['final_sha256'], moves_sha256=optics.digest(d['moves']),
                frame_sha256=meta['sha256'], pose_sha256=pose, stamp=stamp, states=wall['states'],
                reference=original, receipt=d['first_review'], checks=checks, passed=all(checks.values()))


def visibility(clear, tip, spec):
    with np.load(clear, allow_pickle=False) as a, np.load(tip, allow_pickle=False) as b:
        rgb, z, far = a['rgb'], a['depth'], float(a['far'])
        color, depth = b['rgb'], b['depth']
    roi, region = replay.full.reference_regions(rgb, z, far, 2)
    blocked = replay.full.visibility((z[roi]-depth[roi]) >= .002, region, 'tip')
    visible = replay.shifted.visible_core(rgb[roi], z[roi], color[roi], depth[roi], region)
    valid = (visible > 0 and blocked['met'] and spec['min_fraction'] <= blocked['fraction'] <= spec['max_fraction'])
    return dict(**blocked, visible_core_px=visible, partial=valid)


def pair(job):
    root, batch, ref, previous, outcomes = job
    name = ref['name']
    row = dict(name=name, paired=False, passed=False)
    with trial.calibration(batch['center_m']):
        fk, runtime = camera.model(), first.sweep.LuaRuntime()
        for arm in batch['confirmation']['arms']:
            folder = root/arm/name
            try:
                row[arm] = score(folder, dict(batch, arm=arm), ref, previous, outcomes[arm][name], fk, runtime)
            except Exception as exc:
                row[arm] = dict(outcome=outcomes[arm][name], passed=False, error=f'{type(exc).__name__}: {exc}')
    clear, tip = row['clear'], row['tip']
    if 'error' not in clear and 'error' not in tip:
        row['paired'] = all(clear[k] == tip[k] for k in ('support_sha256', 'moves_sha256', 'final_sha256',
                                                        'pose_sha256', 'stamp'))
        images = [optics.verify(root[k]/name/'006_review.npz', row[k]['frame_sha256']) for k in ('clear', 'tip')]
        row['visibility'] = visibility(*images, batch['visibility'])
        row['passed'] = all((row['paired'], row['visibility']['partial'], clear['passed'], tip['passed']))
    return row


def totals(rows):
    return dict(scheduled=2*len(rows), verified_clear=sum(r['clear']['passed'] for r in rows),
                verified_refusals=sum(r['tip']['passed'] for r in rows), matched=sum(r['paired'] for r in rows),
                passed_pairs=sum(r['passed'] for r in rows), passed=len(rows) == 5 and all(r['passed'] for r in rows))


def verify(root, workers):
    batch, refs = run.registration()
    pin = base.sha256(root/'registration.json')
    check(optics.digest(batch) == pin and base.sha256(first.sweep.TISSUE) == base.load(first.sweep.SPEC)['tissue_sha256'],
          'changed batch or native sweep')
    previous = base.load(replay.SHADOW)['cases']
    outcomes = {}
    for arm in batch['confirmation']['arms']:
        optics.verify(root/arm/'registration.json', optics.digest(dict(batch, arm=arm)))
        outcomes[arm] = base.load(root/arm/'outcomes.json')
        check(set(outcomes[arm]) == set(batch['cases']), 'missing arm slot')
    jobs = [(root, batch, ref, prev, outcomes) for ref, prev in zip(refs, previous, strict=True)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(pair, jobs):
            print(row['name'], row['passed'], row['clear'].get('error', ''), row['tip'].get('error', ''), flush=True)
            rows.append(row)
    return dict(id=batch['stage'], protocol=batch['confirmation'], registration_sha256=pin,
                sources=batch['confirmation_sources'], cases=rows, further_motion_authorized=False, **totals(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    doc = verify(args.root, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, doc)
    print(totals(doc['cases']))
    raise SystemExit(0 if doc['passed'] else 1)
