"""Paired replay of the translated native jaw tip and the centered parent experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import verify_phase3_entrance_wall as audit
import run_phase3_entrance_partial as run
from run_phase3_entrance_partial import base, check, optics


def visible_core(original, depth, rgb, z, domain):
    visible = domain & (z == depth) & (rgb == original).all(axis=-1)
    return int(ndimage.binary_erosion(visible, structure=audit.reader.strips.FOOTPRINT).sum())


def inspect_pair(folder, row, parent_folder, parent, plan):
    case = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    ref = base.load(optics.verify(parent_folder/'result.json', parent['result_sha256']))
    check(ref['batch_sha256'] == plan['parent_registration_sha256'], 'different parent experiment')
    for path, result in ((folder, case), (parent_folder, ref)):
        optics.verify(path/'support.npz', result['support_sha256'])
    control = parent['views']['clear']['sha256']
    optics.verify(parent_folder/'clear/native_review.npz', control)
    clear, tip = (row['views'][k] for k in ('clear', 'tip'))
    matched = control == clear['sha256'] and ref['support_sha256'] == case['support_sha256']
    with np.load(optics.verify(folder/'clear/native_review.npz', clear['sha256']), allow_pickle=False) as f:
        original, depth, far = f['rgb'], f['depth'], float(f['far'])
    roi, domain = audit.reference_regions(original, depth, far, 3 if row['mask'] == 127 else 2)
    with np.load(optics.verify(folder/'tip/native_review.npz', tip['sha256']), allow_pickle=False) as f:
        visible = visible_core(original[roi], depth[roi], f['rgb'][roi], f['depth'][roi], domain)
    obs = tip['visibility']
    partial = bool(visible and obs['met'] and plan['min_fraction'] <= obs['fraction'] <= plan['max_fraction'])
    return dict(matched=matched, visible_core_px=visible, partial=partial,
                support_sha256=case['support_sha256'], parent_result_sha256=parent['result_sha256'])


def score(job):
    args, parent_folder, parent, plan = job
    row = audit.score(args)
    check(all(row[k] == parent[k] for k in ('name', 'source', 'mask')), 'crossed pair')
    row.update(matched=False, partial=False)
    if row['acquired'] and parent['acquired']:
        row.update(inspect_pair(args[0], row, parent_folder, parent, plan))
    row['passed'] = row['passed'] and row['matched'] and row['partial']
    return row


def totals(rows):
    acquired = [r for r in rows if r['acquired']]
    tips = [r['views']['tip'] for r in acquired]
    return dict(scheduled=len(rows), acquired=len(acquired), matched=sum(r['matched'] for r in rows),
                uncut=sum(r['uncut'] for r in acquired), clear=sum(r['views']['clear']['passed'] for r in acquired),
                partial=sum(r['partial'] for r in rows), accepted_partial=sum(t['candidate'] for t in tips),
                restored=sum(r['restored'] for r in acquired), verified=sum(r['passed'] for r in rows),
                passed=len(rows) == 15 and all(r['passed'] for r in rows))


def verify(root, previous, summary, workers):
    batch = run.registration()
    plan = batch['partial']
    parent = base.load(summary)
    pin = base.sha256(root/'registration.json')
    outcomes = base.load(root/'outcomes.json')
    check(pin == optics.digest(batch) and set(outcomes) == set(batch['slots'])
          and base.sha256(previous/'registration.json') == plan['parent_registration_sha256']
          == parent['registration_sha256'] and not parent['controller_authorized']
          and [r['name'] for r in parent['cases']] == list(batch['slots'])
          and all(parent[k] == v for k, v in audit.totals(parent['cases']).items()), 'unbound controls')
    jobs = []
    for ref in parent['cases']:
        k = ref['name']
        slot = batch['slots'][k]
        args = (root/k, slot, pin, batch['joint']['preload_sha256'][k],
                batch['expected'][slot['source']], batch['entrance'], outcomes[k])
        jobs.append((args, previous/k, ref, plan))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(score, jobs):
            print(row['name'], row['passed'], row.get('error', ''), flush=True)
            rows.append(row)
    return dict(id=batch['stage'], registration_sha256=pin, protocol=plan,
                sources=batch['partial_sources'], parent_sha256=base.sha256(summary),
                cases=rows, controller_authorized=False, **totals(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('previous', type=Path)
    p.add_argument('summary', type=Path)
    p.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    doc = verify(args.root, args.previous, args.summary, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, doc)
    print(totals(doc['cases']))
