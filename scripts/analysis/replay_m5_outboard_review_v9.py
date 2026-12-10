"""Seal the opposed-view and outboard-station result without authorizing motion."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_lateral_review_v8 import load_run
from replay_m5_retained_print_v7 import ROOT, read, read_frame, sha, write
from m5_outboard_review_v9 import measure

SPEC = ROOT/'config/task/m5_outboard_review_v9.json'
BASE = ROOT/'validation/task/m5_lateral_review_v8_nominal'


def review(run, frames):
    events = [x for x in run.get('events', []) if x['event'] == 'retained_coded_exposure'
              and x['phase'] == 'review']
    if not events:
        return dict(status='NOT_CAPTURED', marker_usable=False, local_mm=None)
    record, = events
    frame = frames/record['file']
    if frame.parent != frames or sha(frame) != record['frame_sha256']:
        raise ValueError('unsealed review frame')
    inner = read_frame(frame)
    with np.load(frame, allow_pickle=False) as f:
        raw = f['depth']
        depth = np.where((raw > 0) & (raw <= np.float32(inner['far'])), raw, np.nan)
        out = measure(f['rgb'], depth, inner['focal'], inner['far'], inner)
    return dict(tick=record['tick'], frame_sha256=record['frame_sha256'],
                camera_R=inner['camera_R'], camera_t=inner['camera_t'],
                marker_usable=inner['marker_usable'], **out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--frames', type=Path, required=True)
    a = p.parse_args()
    prior, run = (load_run(folder, policy) for folder, policy in (
        (BASE, 'lateral_review_v8'), (a.folder, 'outboard_review_v9')))
    past = read(BASE/'decision.json')
    if sha(BASE/'optical.json') != past['optical_sha256'] or sha(BASE/'nominal.json') != past['nominal_sha256']:
        raise ValueError('previous result was changed')
    observation = review(run, a.frames)
    deps = (SPEC, Path(__file__).resolve(), *(ROOT/'scripts/vision'/n for n in (
        'm5_outboard_review_v9.py', 'm5_retained_print_v7.py', 'indexed_reference.py',
        'bilateral_surface.py', 'cut_perception.py')), *(Path(__file__).with_name(n) for n in (
        'replay_m5_retained_print_v7.py', 'replay_m5_lateral_review_v8.py')),
        ROOT/'scripts/learn/tip_marker_gate_dev.py')
    optical = a.folder/'optical.json'
    write(optical, dict(review=observation, source_pins={f.resolve().relative_to(ROOT).as_posix(): sha(f)
                                                         for f in deps}))
    a_move, b_move = ([e for e in r.get('events', []) if e['event'] == 'closed_active_look'] for r in (prior, run))
    cutoff = a_move[0]['tick'] if len(a_move) == len(b_move) == 1 and a_move[0]['tick'] == b_move[0]['tick'] else None
    matched = cutoff is not None and all(
        [x for x in prior[k] if x['tick'] <= cutoff] == [x for x in run[k] if x['tick'] <= cutoff]
        for k in ('observations', 'perception'))
    if 'tick' in observation:
        sample, = [x for x in run['observations'] if x['tick'] == observation['tick']]
        length = sample['cut_length_m']
    else:
        length = None
    result = dict(optical_sha256=sha(optical), nominal_sha256=sha(a.folder/'nominal.json'),
                  approach_identical=bool(matched), review_moves=b_move, independent_length_m=length,
                  status=observation['status'], same_frame_marker=observation['marker_usable'],
                  positive_open_rows=observation.get('positive_open_rows', []),
                  ready=run.get('actual_ready'), closed=run.get('actual_closed'),
                  state=run.get('final_state'), reason=run.get('reason') or run.get('error'),
                  safety_clean=bool(run.get('observations') and not run.get('error') and
                                    all(not (x['torn'] or x['faults']) and x['cut_length_m'] <= .010+1e-12
                                        for x in run['observations'])), authorizes_motion=False)
    write(a.folder/'decision.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
