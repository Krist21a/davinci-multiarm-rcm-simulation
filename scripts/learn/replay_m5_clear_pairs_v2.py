"""Read guarded medium-view frames without giving the controller their verdicts."""
import argparse
import io
import json
import math
from pathlib import Path

import numpy as np

from m5_temporal_coded import (CutPerception, Exposure, INTACT_ROW, OPEN_ROW, PRESENT,
                               _boundary, _usable, classify, patch_features)
from replay_m5_temporal_coded import capture_source_matches
from tip_data import REPO, sha, write_json

PLAN = REPO / 'config/task/m5_guarded_post_bite_v2.json'


def load_view(root, row, tcp):
    view = row['views']['medium']
    name = view['file']
    if Path(name).name != name:
        raise ValueError('image must be inside the registered capture')
    raw = (root/'rgbd'/name).read_bytes()
    if sha(raw) != view['sha256']:
        raise ValueError('image digest mismatch')
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        if set(payload.files) != {'rgb', 'depth', 'cam_R', 'cam_t', 'focal', 'far', 'angle_rad'}:
            raise ValueError('unexpected sensor payload')
        im, raw_depth, R, t = (payload[k] for k in ('rgb', 'depth', 'cam_R', 'cam_t'))
        focal, far, angle = (float(payload[k].item()) for k in ('focal', 'far', 'angle_rad'))
    w, h = 2560, 1920
    if (im.shape != (h, w, 3) or im.dtype != np.uint8 or raw_depth.shape != (h, w)
            or raw_depth.dtype != np.float32 or not all(math.isfinite(x) for x in (focal, far, angle))
            or abs(angle - math.pi/4) > 1e-6 or abs(far-.3) > 1e-6
            or not math.isclose(focal, (.5*w)/math.tan(angle/2), rel_tol=1e-9)
            or R.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(R) <= 0
            or tcp.shape != (3,) or not np.isfinite(tcp).all()):
        raise ValueError('invalid medium exposure calibration')
    z = np.where((raw_depth > 0) & (raw_depth <= np.float32(far)), raw_depth, np.nan)
    certificate = classify(im, z, focal=focal, principal=(w/2, h/2))
    estimator = CutPerception(w, h, focal, far, (0, 0, 0), tcp_local=tcp, ray_marker_fit=True)
    marker, _ = estimator._scissors(im.astype(np.float32), z)
    marker.update(uv_px=marker.get('tip_uv'), xyz_m=marker.get('tip'))
    features = patch_features(z, (w, h, focal, far), marker)
    exposure = Exposure(row['tick'], 'medium', tuple(map(tuple, certificate.get('states', ()))),
                        certificate['local_mm'], features is not None and features[-1] >= -3.)
    return exposure, R, t


def observed_end(start, before, after):
    """Same positive-prefix rule as v1, after v2 has bound the acquisition window."""
    if start is None or not _usable(before, 'medium') or not _usable(after, 'medium'):
        return None
    a, b = before.faces, after.faces
    if (any(PRESENT in row for rows in (a, b) for row in rows[:start])
            or (start and (a[start-1] != OPEN_ROW or b[start-1] != OPEN_ROW))
            or not _boundary(a, start)):
        return None
    end = start
    while end < len(b) and b[end] == OPEN_ROW:
        if PRESENT not in a[end]:
            return None
        end += 1
    return end if _boundary(b, end) else None


def bound_window(row, prior):
    before, after = row['before'], row['after']
    if prior is None or before != prior or after is None:
        return False
    t0, tc, tb, t1 = before['tick'], row['closure_tick'], row['backoff_tick'], after['tick']
    epochs = before['epoch'], row['closure_epoch'], after['epoch']
    times = before['sim_time'], after['sim_time']
    return (all(type(t) is int and t > 0 for t in (t0, tc, tb, t1))
            and all(type(e) is int and e >= 0 for e in epochs)
            and t0 <= tc and tb == tc+1 and t1 == tb+1
            and all(math.isfinite(t) for t in times) and 0 <= times[0] < times[1]
            and len(set(epochs)) == 1)


def describe(e):
    return dict(tick=e.tick, faces=e.faces, local_mm=e.local_mm, marker_usable=e.marker_usable)


def replay(root, manifest):
    tcp = np.asarray((manifest['calibration'] or {}).get('tcp_local'), float)
    prior, poses, prefix = manifest['seed'], None, None
    if prior:
        poses = load_view(root, prior, tcp)
        e = poses[0]
        if _usable(e, 'medium') and all(row == INTACT_ROW for row in e.faces):
            prefix = 0
    output = dict(seed=describe(poses[0]) if poses else None, seed_prefix=prefix, attempts=[],
                  can_authorize_motion=False)
    for index, row in enumerate(manifest['attempts'], 1):
        if row['attempt'] != index or (row['accepted'] is not None and type(row['accepted']) is not bool):
            raise ValueError('invalid attempt chronology')
        if row['after'] is not None and row['accepted'] is not True:
            raise ValueError('post-bite exposure without an accepted closure')
        after = load_view(root, row['after'], tcp) if row['after'] is not None else None
        bound = bool(row['accepted'] is True and bound_window(row, prior) and poses and after
                     and all(np.allclose(a, b, rtol=0, atol=1e-6)
                             for a, b in zip(poses[1:], after[1:], strict=True)))
        delta, transitions = None, []
        if bound:
            transitions = [j for j, (a, b) in enumerate(zip(poses[0].faces, after[0].faces))
                           if PRESENT in a and b == OPEN_ROW]
            end = observed_end(prefix, poses[0], after[0])
            if end is not None:
                delta = end-prefix
            prefix = end
        elif row['accepted'] is not False:
            prefix = None
        output['attempts'].append(dict(attempt=index, accepted=row['accepted'], window_bound=bound,
                                       after=describe(after[0]) if after else None,
                                       observed_row_transitions=transitions, delta_rows=delta, prefix=prefix))
        if row['accepted'] is not False:
            prior, poses = row['after'], after
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    reg_raw = (args.data/'registration.json').read_bytes()
    capture = (args.data/'capture.json').read_bytes()
    manifest, registration = json.loads(capture), json.loads(reg_raw)
    if (manifest['registration_sha256'] != sha(reg_raw)
            or registration['protocol'] != json.loads(PLAN.read_bytes())
            or any(not capture_source_matches(name, pin) for name, pin in registration['sources'].items())):
        raise ValueError('invalid registered acquisition')
    write_json(args.out, dict(capture_sha256=sha(capture), acquisition_sha256=sha(reg_raw),
                              replay_sha256=sha(Path(__file__).read_bytes()),
                              **replay(args.data, manifest)))


if __name__ == '__main__':
    main()
