"""Distinguish lost framing from possible local foreground in sealed M5 images."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from replay_m5_lateral_review_v8 import load_run
from replay_m5_retained_print_v7 import ROOT, read, sha, write
from cut_perception import MARKER_COLOURS, _mask, _sheet_mask
from m5_outboard_review_v9 import decode_outboard
from m5_retained_print_v7 import decode


PLAN = ROOT/'config/task/m5_review_visibility_audit_v10.json'
REPORTS = ROOT/'validation/task'
NAMES = ('distal', 'proximal', 'third')


def marker_audit(scissors, im, focal):
    w, h = im.shape[1::-1]
    origin = np.array([w/2, h/2])
    f70 = 640/math.tan(math.radians(35))
    measurements = {}
    radians = []
    for name, color in zip(NAMES, MARKER_COLOURS, strict=True):
        native = np.asarray(scissors[name+'_uv'], dtype=float)
        if native.shape != (2,) or not np.isfinite(native).all():
            raise ValueError('native optical centroid unavailable')
        tangent = (native-[640., 480.])/f70
        uv = origin+focal*tangent
        lower = 2*math.atan((w/2)*max(abs(tangent)/(origin-4)))
        radians.append(lower)
        away = min(*uv, *(2*origin-1-uv))
        measurements[name] = dict(native_70_uv=native.tolist(), predicted_45_uv=uv.tolist(),
                                  signed_edge_clearance_px=float(away),
                                  framing='OUTSIDE' if away < 0 else 'AT_EDGE' if away < 4 else 'INSIDE',
                                  actual_45_colour_pixels=int(_mask(im, color).sum()))
    return dict(native_70_valid=bool(scissors['valid']), marker=measurements,
                minimum_centroid_hfov_deg=math.degrees(max(radians)))


def row9_search(im, depth, focal, far):
    h, w = depth.shape
    inner, outer = decode(im), decode_outboard(im)
    sheet = _sheet_mask(im)
    valid = np.isfinite(depth) & (depth > 0) & (depth < far*.999)
    report = {}

    def support(row, lane):
        ys, xs = np.nonzero((outer == 4*row+lane) & valid)
        z = depth[ys, xs]
        p = np.column_stack(((w/2-xs)*z/focal, (h/2-ys)*z/focal, z))
        return len(xs), np.median(p, axis=0) if len(xs) else None

    def code(v, u):
        a, b = int(outer[v, u]), int(inner[v, u])
        if a >= 0:
            return f'outer_row{a//4}_lane{a%4}'
        if b >= 0:
            return f'inner_row{b//8}_lane{b%8}'
        return 'undecoded_pink' if sheet[v, u] else 'unidentified_non_sheet'

    for lane in (2, 3):
        n8, p8 = support(8, lane)
        n9, _ = support(9, lane)
        n10, p10 = support(10, lane)
        row = dict(row8_pixels=n8, row9_pixels=n9, row10_pixels=n10, probes=[])
        report[str(lane)] = row
        if min(n8, n10) < 3:
            continue
        row.update(row8_median_camera_m=p8.tolist(), row10_median_camera_m=p10.tolist())
        for q in (.25, .5, .75):
            x, y, z = (1-q)*p8+q*p10
            u, v = np.rint([w/2-focal*x/z, h/2-focal*y/z]).astype(int)
            probe = dict(fraction=q, uv=[int(u), int(v)], proxy_z_mm=1000*float(z))
            row['probes'].append(probe)
            if not (2 <= u < w-2 and 2 <= v < h-2):
                continue
            neighbourhood = [(j, i) for j in range(v-2, v+3) for i in range(u-2, u+3) if valid[j, i]]
            front = [(j, i) for j, i in neighbourhood if depth[j, i] < z-.0005]
            probe.update(measured_center_rgb=im[v, u].astype(int).tolist(), center_code=code(v, u),
                         valid_pixels=len(neighbourhood),
                         median_measured_depth_mm=float(1000*np.median([depth[j, i] for j, i in neighbourhood]))
                         if neighbourhood else None,
                         foreground=dict(Counter(code(j, i) for j, i in front)))
    return report


def frame(run, pins, root):
    events = [e for e in run['events'] if e['event']=='retained_coded_exposure' and e['phase']=='review']
    event, = events
    file = root/event['file']
    expected = event['frame_sha256']
    if file.parent != root or sha(file) != expected or expected != pins['frame_sha256']:
        raise ValueError('mismatched review frame')
    if event['tick'] != pins['tick']:
        raise ValueError('optical frame not at pinned tick')
    row, = [r for r in run['perception'] if r['tick']==event['tick']]
    with np.load(file, allow_pickle=False) as f:
        im, z, focal, far = (f[k] for k in ('rgb', 'depth', 'focal', 'far'))
        R, t = f['cam_R'], f['cam_t']
        psi = f['hfov_rad'].item()
    if (im.shape != (1920, 2560, 3) or im.dtype != np.uint8 or z.shape != im.shape[:2]
            or not math.isclose(psi, math.pi/4, abs_tol=1e-6)
            or not math.isclose(focal.item(), 1280/math.tan(psi/2), rel_tol=1e-9)
            or not np.array_equal(R, pins['camera_R']) or not np.array_equal(t, pins['camera_t'])):
        raise ValueError('camera readback changed')
    return expected, row['estimate']['scissors'], im, z, focal.item(), far.item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('v8-frames', 'v9-frames', 'out'):
        p.add_argument('--'+arg, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    paths = (PLAN, Path(__file__).resolve(), *(ROOT/'scripts/vision'/s for s in (
        'cut_perception.py', 'm5_retained_print_v7.py', 'm5_outboard_review_v9.py')),
        *(Path(__file__).with_name(s) for s in ('replay_m5_lateral_review_v8.py',
                                              'replay_m5_retained_print_v7.py')))
    write(a.out/'registration.json', dict(protocol=read(PLAN), sources={
        f.resolve().relative_to(ROOT).as_posix(): sha(f) for f in paths}))
    output = {}
    for version, policy, root in ((8, 'lateral_review_v8', a.v8_frames),
                                  (9, 'outboard_review_v9', a.v9_frames)):
        folder = REPORTS/f'm5_{policy}_nominal'
        optical, raw = folder/'optical.json', folder/'nominal.json'
        decision = read(folder/'decision.json')
        if (sha(optical) != decision['optical_sha256'] or sha(raw) != decision['nominal_sha256']):
            raise ValueError('archived review digest changed')
        view = read(optical)
        pins = view['views']['lateral'] if version == 8 else view['review']
        identity, scissors, im, depth, focal, far = frame(load_run(folder, policy), pins, root)
        result = marker_audit(scissors, im.astype(np.float32), focal)
        if version == 9:
            result['row9_search'] = row9_search(im, depth, focal, far)
        output[f'v{version}'] = dict(frame_sha256=identity, optical_sha256=sha(optical), **result)
    write(a.out/'diagnostic.json', dict(views=output, authorizes_motion=False))


if __name__=='__main__':
    main()
