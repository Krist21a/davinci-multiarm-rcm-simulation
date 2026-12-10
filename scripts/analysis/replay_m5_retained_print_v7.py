"""Seal evidence from the retained print before joining independent run scores."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

from replay_m5_local_endpoint_v2 import ROOT, read, sha, write

sys.path.insert(0, str(ROOT/'scripts/learn'))
from cut_perception import CutPerception
from m5_retained_print_v7 import measure
from tip_marker_gate_dev import patch_features

PLAN = ROOT/'config/task/m5_retained_print_v7.json'


def read_frame(path):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {'rgb', 'depth', 'cam_R', 'cam_t', 'focal', 'far', 'hfov_rad', 'tcp_local'}:
            raise ValueError('unexpected depth frame format')
        rgb, z, R, t, tcp = (f[k] for k in ('rgb', 'depth', 'cam_R', 'cam_t', 'tcp_local'))
        focal, far, angle = (f[k].item() for k in ('focal', 'far', 'hfov_rad'))
    if (rgb.shape != (1920, 2560, 3) or rgb.dtype != np.uint8 or z.shape != rgb.shape[:2]
            or z.dtype != np.dtype('<f4') or (R.shape, t.shape, tcp.shape) != ((3, 3), (3,), (3,))
            or not np.isfinite([*R.ravel(), *t, *tcp, focal, far, angle]).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(R) <= 0
            or not 0 < far <= .5 or abs(angle-math.pi/4) > 1e-6
            or not math.isclose(focal, 1280/math.tan(angle/2), rel_tol=1e-9)):
        raise ValueError('unexpected sensor readback')
    depth = np.where((z > 0) & (z <= np.float32(far)), z, np.nan)
    tip = CutPerception(2560, 1920, focal, far, (0, 0, 0), tcp_local=tcp, ray_marker_fit=True)
    marker, _ = tip._scissors(rgb.astype(np.float32), depth)
    marker.update(uv_px=marker.get('tip_uv'), xyz_m=marker.get('tip'))
    features = patch_features(depth, (2560, 1920, focal, far), marker)
    gate = features is not None and features[-1] >= -3.
    result = measure(rgb, depth, focal, far)
    return dict(camera_R=R.tolist(), camera_t=t.tolist(), focal=focal, far=far,
                marker_usable=bool(gate), local_and_marker=bool(gate and result['local_mm'] is not None),
                **result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder', type=Path, required=True)
    ap.add_argument('--frames', type=Path, required=True)
    args = ap.parse_args()
    reg, raw = args.folder/'registration.json', args.folder/'nominal.json'
    registration, report = read(reg), read(raw)
    if (report['policy'] != 'retained_print_v7' or registration['policy'] != report['policy']
            or sha(reg) != report['registration_sha256']
            or registration['sources']['config/task/m5_retained_print_v7.json'] != sha(PLAN)
            or any(sha(ROOT/k) != v for k, v in registration['sources'].items())):
        raise ValueError('mismatched registered capture')
    optical = args.folder/'optical.json'
    entries = [e for e in report.get('events', []) if e['event'] == 'retained_coded_exposure']
    ticks = [x['tick'] for x in entries]
    if ticks != sorted(set(ticks)):
        raise ValueError('duplicate or unordered optical frames')
    rows = []
    for x in entries:
        path = args.frames/x['file']
        if path.parent != args.frames or sha(path) != x['frame_sha256']:
            raise ValueError('mismatched RGB-D frame')
        metadata = {k: x[k] for k in ('tick', 'phase', 'sim_time', 'preceding_closure_tick',
                                     'file', 'frame_sha256')}
        rows.append(dict(**metadata, **read_frame(path)))
    dependencies = (Path(__file__).resolve(), *(ROOT/'scripts/vision'/x for x in (
        'm5_retained_print_v7.py', 'indexed_reference.py', 'bilateral_surface.py',
        'cut_perception.py')), ROOT/'scripts/learn/tip_marker_gate_dev.py')
    write(optical, dict(rows=rows, reader_sources={p.relative_to(ROOT).as_posix(): sha(p)
                                                   for p in dependencies}))
    observations = report.get('observations', [])
    lengths = {x['tick']: x['cut_length_m'] for x in observations}
    decision = dict(optical_sha256=sha(optical), run_sha256=sha(raw), run_id=report['run_id'],
                    state=report.get('final_state'), reason=report.get('reason') or report.get('error'),
                    actual_closed=report.get('actual_closed'), actual_ready=report.get('actual_ready'),
                    review=[dict(tick=r['tick'], structural_m=lengths[r['tick']],
                                 station_counts=r.get('station_counts'), local_mm=r['local_mm'],
                                 marker_usable=r['marker_usable'], open_rows=r.get('positive_open_rows'))
                            for r in rows if r['phase'] == 'review'],
                    exposure_lengths=[dict(phase=r['phase'], tick=r['tick'], structural_m=lengths[r['tick']])
                                      for r in rows], scored_8=False, scored_10=False,
                    prefix_proven=False, authorizes_motion=False)
    decision['scored_8'] = any(abs(lengths[x['tick']]-.008) < 1e-12 for x in rows)
    decision['scored_10'] = any(abs(lengths[x['tick']]-.010) < 1e-12 for x in rows)
    write(args.folder/'decision.json', decision)
    print(decision, flush=True)


if __name__ == '__main__':
    main()
