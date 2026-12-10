"""Separate row-9 bank sampling from projection error on frozen RGB-D frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/vision'))

import cut_perception as cp
import material_coordinate as mc
import row9_terminal as historic

PLAN = ROOT / 'config/task/m5_near_lip_dev_v1_1.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def summarize(points, field, limit):
    side, longitudinal = points.T
    hits = longitudinal[(side > 0) & (side <= limit)]
    field['pairs'] = len(hits)
    field['offset_mm'] = float(np.median(hits)) if hits.size else None


def transect(points, bands, limit, tolerance):
    side, longitudinal = points.T
    groups = [points[(side >= lo) & (side < hi)] for lo, hi in bands]
    result = dict(band_pairs=list(map(len, groups)), offset_mm=None)
    if min(map(len, groups)) < mc.MIN_PAIRS or min(g[:, 0].min() for g in groups) > limit + .5:
        return result
    x, y = np.array([np.median(g, axis=0) for g in groups]).T
    slope, intercept = np.polyfit(x, y, 1)
    residual = float(np.max(abs(slope*x + intercept - y)))
    result['max_residual_mm'] = residual
    if residual <= tolerance and limit <= x.max():
        result['offset_mm'] = float(slope*limit + intercept)
    return result


def measure(im, z, R, t, f, estimate, plan):
    cut, tissue = estimate.get('cut') or {}, estimate.get('tissue') or {}
    out = dict(status='UNKNOWN', reason='no direct current slit and valid tool')
    if (not (estimate.get('scissors') or {}).get('valid') or not tissue.get('valid')
            or not cut.get('front_valid') or cut.get('mode') not in ('slit', 'bank_slit')
            or (cut.get('slit_px') or 0) < historic.MIN_SLIT_PX):
        return out
    front, center = (R.T @ (np.asarray(p)-t) for p in (cut['front'], tissue['centroid']))
    axis, normal = (R.T @ np.asarray(v) for v in (cut['direction'], tissue['normal']))
    lateral = np.cross(normal, axis)
    if (not np.isfinite((front, center, axis, normal)).all() or np.linalg.norm(lateral) < 1e-8
            or not (0 < front[2] < .3) or im.shape != z.shape+(3,)):
        return dict(out, reason='unusable optical geometry')
    lateral /= np.linalg.norm(lateral)
    h, w = z.shape
    camera = cp.CutPerception(w, h, f, .3, [0, 0, 0])
    along, across, _ = camera._plane_coords(center, normal, axis, lateral)
    mask = cp._sheet_mask(im)
    label = np.full((h, w), -1, np.int8)
    for i, color in enumerate(mc.COLORS):
        label[mask & (np.linalg.norm(im - 255*np.array(color), axis=-1) <= mc.COLOR_TOL)] = i
    planar, depth = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a, b = np.s_[:h-dy, :w-dx], np.s_[dy:, dx:]
        asc = along[a] < along[b]
        za, zb = z[a], z[b]
        valid = ((np.where(asc, label[a], label[b]) == 2) & (np.where(asc, label[b], label[a]) == 3)
                 & np.isfinite(za) & np.isfinite(zb) & (za > 0) & (zb > 0)
                 & (za < .3) & (zb < .3) & (abs(za-zb) <= mc.DEPTH_EVIDENCE_M))
        v, u = np.nonzero(valid)
        pz = za[valid]+zb[valid]
        # Camera rays at the two actual pixel centers, not at the global sheet plane.
        px = ((w/2-u)*pz - dx*zb[valid])/f
        py = ((h/2-v)*pz - dy*zb[valid])/f
        delta = .5*np.column_stack((px, py, pz))-front
        depth.append(1000*np.column_stack((delta @ lateral, delta @ axis)))
        planar.append(1000*np.column_stack((
            (.5*(across[a]+across[b]))[valid] - (front-center) @ lateral,
            (.5*(along[a]+along[b]))[valid] - (front-center) @ axis)))
    flat, xyz = np.concatenate(planar), np.concatenate(depth)
    finite = np.isfinite(flat).all(axis=1) & np.isfinite(xyz).all(axis=1)
    flat, xyz = flat[finite], xyz[finite]
    bands, limit, tol = plan['bands_mm'], plan['near_limit_mm'], 1000*historic.LIMIT_M
    banks = []
    for sign in (-1, 1):
        sign_columns = [sign, 1]
        plane_bank, xyz_bank = flat*sign_columns, xyz*sign_columns
        plane_near, xyz_near = {}, {}
        summarize(plane_bank, plane_near, limit)
        summarize(xyz_bank, xyz_near, limit)
        shared = (plane_bank[:, 0] > 0) & (plane_bank[:, 0] <= limit)
        paired_offset = float(np.median(xyz_bank[shared, 1])) if shared.any() else None
        banks.append(dict(plane_near=plane_near, measured_depth_near=xyz_near,
                          measured_depth_same_planar_pairs_mm=paired_offset,
                          depth_transect=transect(xyz_bank, bands, limit, tol)))
    chart = cut.get('material_chart') or {}
    chart_offset = None
    knots = chart.get('material_knots_m', [])
    row9 = [i for i, k in enumerate(knots) if abs(k-.009) < 1e-12]
    if chart.get('valid') and len(row9) == 1 and cut.get('material_start') is not None:
        chart_offset = float(1000*(chart['projected_knots_m'][row9[0]] -
                             (np.asarray(cut['front'])-np.asarray(cut['material_start']))
                             @ np.asarray(cut['direction'])))
    out.update(banks=banks, chart_row9_offset_mm=chart_offset, old_progress_m=cut.get('progress_m'))
    near = [b[key] for b in banks for key in ('plane_near', 'measured_depth_near')]
    if min(row['pairs'] for row in near) < historic.MIN_BANK_PAIRS:
        return dict(out, reason='missing direct bilateral support')
    offsets = [row['offset_mm'] for row in near]
    if all(abs(m) <= tol for m in offsets):
        return dict(out, status='ROW9_MATCH', reason='')
    if all(m > tol for m in offsets):
        return dict(out, status='BELOW', reason='')
    return dict(out, reason='sign disagreement or beyond row 9')


def optics(plan):
    contact, view = (ROOT / plan[k] for k in ('contact_capture', 'same_pose_capture'))
    contact_seal, view_seal = contact/'row9_predictions.json', view/'predictions.json'
    for path, pin in ((contact_seal, 'ad0369f54702e8037327726b353a7df93571d25262a14bbbd47d8a140b543e88'),
                      (view_seal, 'ed90b687af2f98104aa8ad3aae24d812fd1674fb791862f41df5b96f9a9d650e')):
        if sha(path) != pin:
            raise ValueError(f'archive seal mismatch: {path}')
    cases = {}
    for case in plan['cases']:
        archive = read(contact_seal)['cases'][case]
        record = contact/f'{case}_optical.json'
        if sha(record) != archive['optical_sha256']:
            raise ValueError('contact optical records changed')
        meta = read(record)
        if meta['run_id'] != archive['run_id']:
            raise ValueError('contact identity mismatch')
        rows = []
        for row, old in zip(meta['exposure'], archive['entries'], strict=True):
            tick = row['tick']
            frame = contact/f'{case}_frames/{tick:03d}.npz'
            depth = contact/f'{case}_frames/{tick:03d}_depth.npy'
            if (tick != old['tick'] or sha(frame) != old['rgbd_sha256']
                    or sha(depth) != old['depth_sha256']):
                raise ValueError(f'{case}: wrong archived exposure at {tick}')
            with np.load(frame, allow_pickle=False) as data:
                report = measure(data['rgb'].astype(float), np.load(depth, allow_pickle=False),
                                 data['cam_R'], data['cam_t'], float(data['f']), row['estimate'], plan)
            rows.append(dict(tick=tick, size=list(np.load(depth, mmap_mode='r').shape[::-1]),
                             **report))
        cases[case] = dict(run_id=meta['run_id'], frames=rows)
    old_view = read(view_seal)
    if sha(view/'optical.json') != old_view['optical_sha256']:
        raise ValueError('same-pose optical records changed')
    meta = read(view/'optical.json')
    if len(meta['entries']) != 2 or meta['run_id'] != old_view['run_id']:
        raise ValueError('same-pose identity mismatch')
    paired = []
    for row, old in zip(meta['entries'], old_view['readings'], strict=True):
        frame = view/f"view_{row['exposure']}.npz"
        if row['exposure'] != old['exposure'] or sha(frame) != old['image_sha256']:
            raise ValueError('wrong same-pose frame')
        with np.load(frame, allow_pickle=False) as data:
            report = measure(data['rgb'].astype(float), data['observed_depth'], data['cam_R'],
                             data['cam_t'], float(data['f']), row['estimate'], plan)
        paired.append(dict(exposure=row['exposure'], **report))
    return dict(cases=cases, same_pose=dict(run_id=meta['run_id'], frames=paired))


def score(folder, plan):
    sealed = folder/'optical.json'
    pred = read(sealed)
    contact, view = (ROOT / plan[k] for k in ('contact_capture', 'same_pose_capture'))
    contact_oracle = read(contact/'row9_decision.json')
    coverage = set()
    subtarget_matches = {}
    for case, optical in pred['cases'].items():
        path = contact/f'{case}.json'
        if sha(path) != contact_oracle['cases'][case]['report_sha256']:
            raise ValueError('structural report disagrees with historical seal')
        run = read(path)
        if run['run_id'] != optical['run_id']:
            raise ValueError('structural run mismatch')
        lengths = {x['tick']: x['cut_length_m'] for x in run['observations']}
        coverage.update(round(lengths[r['tick']]*1000, 6) for r in optical['frames'])
        subtarget_matches[case] = [r['tick'] for r in optical['frames']
                                   if lengths[r['tick']] < .009-1e-12 and r['status']=='ROW9_MATCH']
    path = view/'labels.json'
    if sha(path) != read(view/'decision.json')['labels_sha256']:
        raise ValueError('same-pose labels changed')
    label = read(path)
    if (label['run_id'] != pred['same_pose']['run_id'] or not label['strict']
            or abs(label['structural_length_m']-.008) > 1e-12):
        raise ValueError('same-pose control is not the registered 8 mm run')
    eight = pred['same_pose']['frames']
    nine = [r for r in pred['cases']['nominal']['frames'] if r['tick'] in (31, 32)]
    no_false_match = not any(subtarget_matches.values()) and all(r['status']!='ROW9_MATCH' for r in eight)
    passed = (no_false_match and len(eight) == len(nine) == 2 and
              all(r['status']=='BELOW' for r in eight) and all(r['status']=='ROW9_MATCH' for r in nine))
    return dict(optical_sha256=sha(sealed), structural_coverage_mm=sorted(coverage),
                subtarget_local_matches=subtarget_matches, nominal_9_target_frames=nine,
                same_pose_8_mm=eight, optical_screen_passed=passed,
                matched_10_mm_available=10 in coverage, live_integration_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    amendment = read(PLAN)
    parent = ROOT / amendment['inherits']
    plan = {**read(parent), **amendment}
    out.mkdir(exist_ok=False)
    write(out/'registration.json', dict(protocol=plan, sources={
        p.relative_to(ROOT).as_posix(): sha(p) for p in
        (PLAN, parent, Path(__file__).resolve(), Path(cp.__file__), Path(mc.__file__), Path(historic.__file__))
    }))
    write(out/'optical.json', optics(plan))
    result = score(out, plan)
    write(out/'decision.json', result)
    print('screen passed:', result['optical_screen_passed'],
          '10 mm available:', result['matched_10_mm_available'], flush=True)
    return int(not result['optical_screen_passed'])


if __name__ == '__main__':
    raise SystemExit(main())
