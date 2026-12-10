"""Compare the frozen forward view and one lateral view without fusing evidence."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_retained_print_v7 import ROOT, read, read_frame, sha, write
from m5_lateral_review_v8 import measure

SPEC = ROOT/'config/task/m5_lateral_review_v8.json'
BASE = ROOT/'validation/task/m5_retained_print_v7_nominal'


def load_run(folder, policy):
    path = folder/'registration.json'
    reg, report = read(path), read(folder/'nominal.json')
    if (reg['policy'] != policy or report['policy'] != policy
            or sha(path) != report['registration_sha256']
            or any(sha(ROOT/f) != digest for f, digest in reg['sources'].items())):
        raise ValueError('mismatched capture registration')
    return report


def optical(run, frames):
    event = [e for e in run.get('events', []) if e['event'] == 'retained_coded_exposure'
             and e['phase'] == 'review']
    if not event:
        return dict(status='NOT_CAPTURED', local_mm=None, marker_usable=False)
    e, = event
    frame = frames/e['file']
    if frame.parent != frames or sha(frame) != e['frame_sha256']:
        raise ValueError('mismatched review frame')
    decoded = read_frame(frame)
    with np.load(frame, allow_pickle=False) as f:
        z, far = f['depth'], decoded['far']
        depth = np.where((z > 0) & (z <= np.float32(far)), z, np.nan)
        alternate = measure(f['rgb'], depth, decoded['focal'], far, decoded)
    return dict(tick=e['tick'], frame_sha256=e['frame_sha256'], camera_R=decoded['camera_R'],
                camera_t=decoded['camera_t'], marker_usable=decoded['marker_usable'],
                nominal_columns_local_mm=decoded['local_mm'], **alternate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--baseline-frames', type=Path, required=True)
    a = p.parse_args()
    forward = load_run(BASE, 'retained_print_v7')
    lateral = load_run(a.folder, 'lateral_review_v8')
    baseline_decision = BASE/'decision.json'
    if sha(BASE/'nominal.json') != read(baseline_decision)['run_sha256']:
        raise ValueError('baseline does not match sealed score')
    outcomes = dict(forward=optical(forward, a.baseline_frames), lateral=optical(lateral, a.frames))
    optical_path = a.folder/'optical.json'
    sources = (SPEC, Path(__file__).resolve(), Path(__file__).with_name('replay_m5_retained_print_v7.py'),
               *(ROOT/'scripts/vision'/name for name in ('m5_lateral_review_v8.py',
                   'm5_retained_print_v7.py', 'indexed_reference.py', 'bilateral_surface.py', 'cut_perception.py')),
               ROOT/'scripts/learn/tip_marker_gate_dev.py')
    write(optical_path, dict(views=outcomes, reader_sources={p.relative_to(ROOT).as_posix(): sha(p)
                                                           for p in sources}))
    before, after = ([e for e in r.get('events', []) if e['event'] == 'closed_active_look']
                     for r in (forward, lateral))
    same = False
    if len(before) == len(after) == 1 and before[0]['tick'] == after[0]['tick']:
        stop = before[0]['tick']
        same = all([x for x in forward[k] if x['tick'] <= stop]
                   == [x for x in lateral[k] if x['tick'] <= stop] for k in ('observations', 'perception'))
    def scored_length(run, view):
        if 'tick' in view:
            row, = [x for x in run['observations'] if x['tick'] == view['tick']]
            return row['cut_length_m']
        return None
    result = dict(optical_sha256=sha(optical_path), nominal_sha256=sha(a.folder/'nominal.json'),
                  baseline_decision_sha256=sha(baseline_decision), approach_identical=same,
                  view_moves=after, state=lateral.get('final_state'),
                  reason=lateral.get('reason') or lateral.get('error'),
                  jaws_closed=lateral.get('actual_closed'), at_ready=lateral.get('actual_ready'),
                  structural_m={k: scored_length(run, outcomes[k])
                                for k, run in (('forward', forward), ('lateral', lateral))},
                  status={k: v['status'] for k, v in outcomes.items()},
                  marker_usable={k: v['marker_usable'] for k, v in outcomes.items()},
                  positive_open_rows={k: v.get('positive_open_rows', []) for k, v in outcomes.items()},
                  authorizes_motion=False)
    write(a.folder/'decision.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
