"""Locate the RGB-D pixels behind v3's local surface abstentions; no control API."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_local_endpoint_v2 import CONTACT, ROOT, VIEW, read, sha, write
from m5_local_endpoint_v3 import _lift, cp, mc, measure, prior

PLAN = ROOT/'config/task/m5_apex_residual_v5.json'
REVIEW = ROOT/'validation/task/m5_endpoint_review_v4_nominal'
COMPARISON = ROOT/'validation/task/m5_local_endpoint_v3'


def edge_masks(sheet, depth, limit):
    edge, jump = (np.zeros(sheet.shape, dtype=bool) for _ in range(2))
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        changed = sheet[a] != sheet[b]
        steep = np.isfinite(depth[a]) & np.isfinite(depth[b]) & (abs(depth[a]-depth[b]) > limit)
        for sl in (a, b):
            edge[sl] |= changed
            jump[sl] |= steep
    return edge, jump


def bank_audit(mask, z, dx, dy, edge, jump, rgb, bound, u, v):
    y, x = np.nonzero(mask)
    d, i, j = z[mask], dx[mask], dy[mask]
    result = dict(pixels=len(x), retained=int((mask & ~edge & ~jump).sum()))
    if len(x) < 3:
        return result
    design = np.column_stack((i, j, np.ones(len(x))))
    coef, _, rank, _ = np.linalg.lstsq(design, 1/d, rcond=None)
    pred = design @ coef
    if rank != 3 or np.any(pred <= 0):
        return result
    res = d-1/pred
    failed = abs(res) > bound
    edge, jump = edge[mask], jump[mask]
    result.update(residual_abs_mm=dict(zip(('median', 'p90', 'max'),
                                          (1000*np.quantile(abs(res), [.5, .9, 1])).tolist())),
                  failed_nearer=int((res < -bound).sum()), failed_farther=int((res > bound).sum()),
                  failed_touching_mask_edge=int((failed & edge).sum()),
                  failed_touching_depth_jump=int((failed & jump).sum()),
                  failed_touching_neither=int((failed & ~edge & ~jump).sum()),
                  nearest_failure_px=float(np.min(np.hypot(x[failed]-u, y[failed]-v))) if failed.any() else None,
                  failed_pixels=[dict(uv=[int(x[k]), int(y[k])], rgb=rgb[y[k], x[k]].tolist(),
                                      z_mm=float(1000*d[k]), residual_mm=float(1000*res[k]),
                                      mask_edge=bool(edge[k]), depth_jump=bool(jump[k]))
                                 for k in np.flatnonzero(failed)])
    return result


def audit(im, z, R, t, f, est, sigma):
    im, z = np.asarray(im), np.asarray(z, dtype=float)
    result = measure(im, z, R, t, f, est, sigma=sigma)
    if 'lift_reasons' not in result:
        raise ValueError('registered frame did not reach local fitting')
    cut, tissue = est['cut'], est['tissue']
    front, center = (R.T@(np.asarray(p)-t) for p in (cut['front'], tissue['centroid']))
    axis, normal = (R.T@np.asarray(p) for p in (cut['direction'], tissue['normal']))
    side = np.cross(normal, axis)
    side /= np.linalg.norm(side)
    h, w = z.shape
    camera = cp.CutPerception(w, h, f, .3, [0, 0, 0])
    u, v = camera._project(front)
    along, across, _ = camera._plane_coords(center, normal, axis, side)
    along -= (front-center)@axis
    across -= (front-center)@side
    y, x = np.indices(z.shape)
    dx, dy = x-u, y-v
    sheet = cp._sheet_mask(im.astype(float))
    valid = np.isfinite(z) & (z > 0) & (z < .3)
    patch = (sheet & valid & (along >= .00025) & (along <= .0025)
             & (abs(across) <= .0025) & (np.hypot(dx, dy) <= 24))
    bound = .0005+3*sigma
    edge, jump = edge_masks(sheet, z, bound)
    masks = [patch & (sign*across > 0) for sign in (-1, 1)]
    audit_banks = [bank_audit(m, z, dx, dy, edge, jump, im, bound, u, v) for m in masks]
    original = [_lift(m, z, dx, dy, front[2], sigma) for m in masks]
    if [why for _, why in original] != list(result['lift_reasons']):
        raise ValueError('audit patch does not reproduce the frozen reader')
    refits = [_lift(m & ~edge & ~jump, z, dx, dy, front[2], sigma) for m in masks]
    lifted = [d for d, _ in refits]
    counter = dict(status='UNKNOWN', lift_reasons=[why for _, why in refits], depths_m=lifted)
    if None not in lifted and abs(lifted[0]-lifted[1]) <= .0005:
        label = np.full(z.shape, -1, np.int8)
        for i, color in enumerate(mc.COLORS):
            label[sheet & (np.linalg.norm(im.astype(float)-255*np.asarray(color), axis=-1) <= mc.COLOR_TOL)] = i
        samples = []
        for sy, sx in ((0, 1), (1, 0)):
            a, b = np.s_[:h-sy, :w-sx], np.s_[sy:, sx:]
            asc = along[a] < along[b]
            hit = (valid[a] & valid[b] & (np.where(asc, label[a], label[b]) == 2)
                   & (np.where(asc, label[b], label[a]) == 3) & (abs(z[a]-z[b]) <= mc.DEPTH_EVIDENCE_M))
            iy, ix = np.nonzero(hit)
            z1 = z[b][hit]
            total = z[a][hit]+z1
            samples.append(.5*np.column_stack((((w/2-ix)*total-sx*z1)/f,
                                                ((h/2-iy)*total-sy*z1)/f, total)))
        points = np.concatenate(samples)
        banks = []
        for sign, d in zip((-1, 1), lifted, strict=True):
            delta = points-front/front[2]*d
            lateral = sign*(delta@side)
            support = (lateral > 0) & (lateral <= prior.BANK_M)
            banks.append(dict(pairs=int(support.sum()), offset_mm=float(1000*np.median(delta[support]@axis))
                              if support.any() else None))
        counter['banks'] = banks
        if all(b['pairs'] >= prior.MIN_BANK_PAIRS for b in banks):
            offsets = [b['offset_mm'] for b in banks]
            if all(abs(o) <= 1000*prior.LIMIT_M for o in offsets):
                counter['status'] = 'ROW9_MATCH'
            elif all(o > 1000*prior.LIMIT_M for o in offsets):
                counter['status'] = 'BELOW'
    return dict(apex_uv=[u, v], original_status=result['status'], original_bank_causes=result['lift_reasons'],
                sigma_m=sigma, v3_banks=audit_banks, counterfactual=counter)


def exposures(review_dir):
    recorded = read(REVIEW/'decision.json')
    if sha(REVIEW/'nominal.json') != recorded['report_sha256']:
        raise ValueError('review run changed')
    row, = recorded['reviewed']
    img = review_dir/row['file']
    if sha(img) != row['frame_sha256']:
        raise ValueError('review exposure changed')
    entry, = [x for x in read(REVIEW/'nominal.json')['perception'] if x['tick'] == row['tick']]
    yield 'review_035', img, None, 'depth', 'focal', entry['estimate'], 0.
    reg = read(COMPARISON/'registration.json')
    if sha(COMPARISON/'optical.json') != read(COMPARISON/'decision.json')['optical_sha256']:
        raise ValueError('comparison replay changed')
    p, q = CONTACT/'row9_predictions.json', VIEW/'predictions.json'
    for path in (p, q):
        if sha(path) != reg['sources'][path.relative_to(ROOT).as_posix()]:
            raise ValueError('historical optical records changed')
    n, v = read(p)['cases']['nominal'], read(q)
    for base, file, pin in ((CONTACT, 'nominal_optical.json', n['optical_sha256']),
                            (VIEW, 'optical.json', v['optical_sha256'])):
        if sha(base/file) != pin:
            raise ValueError('historical exposure estimates changed')
    estimates = {e['tick']:e['estimate'] for e in read(CONTACT/'nominal_optical.json')['exposure']}
    for row in n['entries']:
        k = row['tick']
        if k not in (31, 32):
            continue
        img, depth = (CONTACT/'nominal_frames'/f'{k:03d}{s}' for s in ('.npz', '_depth.npy'))
        if (sha(img), sha(depth)) != (row['rgbd_sha256'], row['depth_sha256']):
            raise ValueError('nominal exposure changed')
        yield f'nominal_{k}', img, depth, 'depth', 'f', estimates[k], 0.
    estimates = {e['exposure']: e['estimate'] for e in read(VIEW/'optical.json')['entries']}
    for row in v['readings']:
        k = row['exposure']
        img = VIEW/f'view_{k}.npz'
        if sha(img) != row['image_sha256']:
            raise ValueError('same-view exposure changed')
        yield f'same_view_{k}', img, None, 'observed_depth', 'f', estimates[k], .0005


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    write(args.out/'registration.json', dict(protocol=read(PLAN), sources={
        p.relative_to(ROOT).as_posix(): sha(p) for p in (
            PLAN, Path(__file__).resolve(), Path(__file__).with_name('replay_m5_local_endpoint_v2.py'),
            REVIEW/'decision.json', COMPARISON/'registration.json', COMPARISON/'decision.json',
            *(ROOT/'scripts/vision'/x for x in ('m5_local_endpoint_v3.py', 'm5_local_endpoint_v2.py',
                                               'cut_perception.py', 'material_coordinate.py', 'row9_terminal.py')))}))
    result = {}
    for name, img, dep, depth_key, focal_key, est, sigma in exposures(args.review_dir):
        with np.load(img, allow_pickle=False) as f:
            z = np.load(dep, allow_pickle=False) if dep is not None else f[depth_key]
            diagnosis = audit(f['rgb'], z, f['cam_R'], f['cam_t'], f[focal_key].item(), est, sigma)
        result[name] = dict(image_sha256=sha(img), depth_sha256=sha(dep) if dep else None, **diagnosis)
    positives, negatives = ('review_035', 'nominal_31', 'nominal_32'), ('same_view_0', 'same_view_1')
    if set(result) != set(positives+negatives):
        raise ValueError('unexpected registered exposure inventory')
    path = args.out/'optical.json'
    write(path, result)
    verdicts = {k:r['counterfactual']['status'] for k, r in result.items()}
    passes = (all(verdicts[k] == 'ROW9_MATCH' for k in positives)
              and all(verdicts[k] == 'BELOW' for k in negatives))
    write(args.out/'decision.json', dict(optical_sha256=sha(path), verdicts=verdicts,
                                         passes=passes, authorizes_motion=False))
    print(verdicts, 'passes:', passes, flush=True)


if __name__ == '__main__':
    main()
