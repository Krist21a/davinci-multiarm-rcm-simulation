"""Seal the passive observation before joining the nominal structural score."""
import argparse
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from replay_m5_lateral_review_v8 import load_run
from replay_m5_retained_print_v7 import ROOT, read, sha, write
from cut_perception import MARKER_COLOURS, CutPerception, _mask
from m5_outboard_review_v9 import measure
from m5_retained_print_v7 import _patch, decode
from tip_marker_gate_dev import patch_features

SPEC = ROOT/'config/task/m5_passive_observer_v13.json'


def central_evidence(im, z, far):
    """The v7 center-face and ink-veto rules, independent of focal length."""
    lab = decode(im)
    y, x = np.nonzero(lab >= 0)
    if not len(x):
        return {}
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    lab, z = lab[roi], z[roi]
    valid = np.isfinite(z) & (z > 0) & (z < far*.999)
    visible, suspect = {}, set()
    for j in range(13):
        for half, lane in ((0, 4), (1, 3)):
            face = lab == 8*j+lane
            if not face.any():
                continue
            suspect.add(j)
            patch = _patch(face & valid, 2)
            near_depth = ndimage.maximum_filter(np.where(patch, z, 0), size=3)
            neighbour = (ndimage.binary_dilation(patch) & valid & (abs(z-near_depth) < .002)
                         & np.isin(lab, [8*j+k for k in (1, 2, 5, 6, 7-lane)]))
            if patch.any() and neighbour.any():
                visible[j, half] = dict(row=j, half=half, pixels=int(patch.sum()))
    return dict(central_faces=list(visible.values()),
                intact_face_pairs=[j for j in range(13) if (j, 0) in visible and (j, 1) in visible],
                openings={j: 'visible central ink' if j in suspect else None for j in range(1, 12)})


def optical(path, design):
    fields = ('rgb', 'depth', 'cam_R', 'cam_t', 'focal', 'far', 'hfov_rad', 'tcp_local')
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(fields):
            raise ValueError('unexpected passive frame format')
        im, raw, R, t, focal, far, angle, tcp = (f[k] for k in fields)
    focal, far, angle = focal.item(), far.item(), angle.item()
    if (im.shape != (1920, 2560, 3) or im.dtype != np.uint8 or raw.shape != im.shape[:2]
            or raw.dtype != np.dtype('<f4') or not (0 < far <= .5)
            or abs(angle-math.pi/3) > 1e-6
            or not math.isclose(focal, 1280/math.tan(angle/2), rel_tol=1e-9)
            or not np.allclose(R, design['camera_to_world_R'], atol=1e-8, rtol=0)
            or not np.allclose(t, design['camera_world_m'], atol=1e-8, rtol=0)
            or tcp.shape != (3,) or not np.isfinite(tcp).all()):
        raise ValueError('registered passive optics or tool calibration did not match')
    rgb = im.astype(np.float32)
    depth = np.where((raw > 0) & (raw <= np.float32(far)), raw, np.nan)
    reader = CutPerception(2560, 1920, focal, far, (0, 0, 0), tcp_local=tcp, ray_marker_fit=True)
    marker, _ = reader._scissors(rgb, depth)
    marker.update(uv_px=marker.get('tip_uv'), xyz_m=marker.get('tip'))
    patch = patch_features(depth, (2560, 1920, focal, far), marker)
    usable = bool(patch is not None and patch[-1] >= -3.)
    center = central_evidence(im, depth, far)
    cut = measure(im, depth, focal, far, center)
    return dict(marker=marker, marker_usable=usable, tip_patch=patch,
                marker_colour_pixels=[int(_mask(rgb, color).sum()) for color in MARKER_COLOURS],
                center_faces=center.get('central_faces', []), focal=focal, hfov_rad=angle,
                local_joint_pass=bool(usable and cut['status'] == 'LOCAL_TARGET'), **cut)


def evidence_path(event, folder):
    path = folder/event['file']
    if path.parent != folder or sha(path) != event['frame_sha256']:
        raise ValueError('unsealed capture')
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder', 'frames', 'reference-frame'):
        p.add_argument('--'+arg, type=Path, required=True)
    a = p.parse_args()
    plan = read(SPEC)
    ref = ROOT/plan['reference']['report']
    design_file = ROOT/plan['design']['file']
    if (sha(design_file) != plan['design']['sha256'] or sha(ref) != plan['reference']['report_sha256']
            or sha(a.reference_frame) != plan['reference']['frame_sha256']):
        raise ValueError('historical v9 state or v12 design pin changed')
    design = read(design_file)[plan['design']['pick']]
    run = load_run(a.folder, 'passive_observer_v13')
    prior = load_run(ref.parent, 'outboard_review_v9')
    hits = [e for e in run.get('events', []) if e['event'] == 'passive_observer_exposure']
    result = dict(status='NOT_CAPTURED', marker_usable=False, local_mm=None, local_joint_pass=False)
    reproduced = False
    if hits:
        event, = hits
        native, = [e for e in run['events'] if e['event'] == 'retained_coded_exposure' and e['phase'] == 'review']
        if (event['tick'] != native['tick'] or event['sim_time'] != native['sim_time']
                or not event['matched_reference_frame'] or not event['main_rgbd_restored']):
            raise ValueError('passive and native images are not from the same held state')
        with (np.load(evidence_path(native, a.frames), allow_pickle=False) as fresh,
              np.load(a.reference_frame, allow_pickle=False) as frozen):
            reproduced = set(fresh.files) == set(frozen.files) and all(
                np.array_equal(fresh[k], frozen[k]) for k in fresh.files)
        if not reproduced:
            raise ValueError('frozen v9 image did not reproduce independently')
        result = dict(tick=event['tick'], frame_sha256=event['frame_sha256'],
                      **optical(evidence_path(event, a.frames), design))

    deps = (Path(__file__).resolve(), SPEC, *(Path(__file__).with_name(n) for n in (
            'replay_m5_retained_print_v7.py', 'replay_m5_lateral_review_v8.py')),
            *(ROOT/'scripts/vision'/n for n in ('m5_outboard_review_v9.py', 'm5_retained_print_v7.py',
              'indexed_reference.py', 'bilateral_surface.py', 'cut_perception.py')),
            ROOT/'scripts/learn/tip_marker_gate_dev.py')
    opt = a.folder/'optical.json'
    write(opt, dict(passive=result, source_pins={f.resolve().relative_to(ROOT).as_posix(): sha(f)
                                                 for f in deps}))
    if hits:
        sample, = [e for e in run['observations'] if e['tick'] == result['tick']]
        length = sample['cut_length_m']
    else:
        length = None
    matching = all(k in run and run[k] == prior[k] for k in ('observations', 'perception', 'checks'))
    summary = dict(optical_sha256=sha(opt), nominal_sha256=sha(a.folder/'nominal.json'),
                   native_frame_array_identical=reproduced, original_channels_identical=matching,
                   structural_m=length, marker_usable=result['marker_usable'],
                   status=result['status'], local_mm=result['local_mm'],
                   positive_open_rows=result.get('positive_open_rows', []),
                   local_joint_pass=bool(reproduced and matching and result['local_joint_pass']
                                         and length is not None and .009 <= length <= .010),
                   closed=run.get('actual_closed'), state=run.get('final_state'),
                   ready=run.get('actual_ready'), reason=run.get('error') or run.get('reason'),
                   prefix_proven=False, authorizes_motion=False)
    write(a.folder/'decision.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
