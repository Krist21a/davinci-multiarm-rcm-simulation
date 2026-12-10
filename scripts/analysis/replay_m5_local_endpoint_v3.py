"""Replay registered raw and noisy RGB-D without exposing structural labels to the reader."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_local_endpoint_v2 import CONTACT, ROOT, VIEW, read, sha, write
from m5_local_endpoint_v3 import measure

PLAN = ROOT/'config/task/m5_sweep_reserve_v3.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    original = CONTACT/'row9_predictions.json'
    paired = VIEW/'predictions.json'
    if (sha(original) != 'ad0369f54702e8037327726b353a7df93571d25262a14bbbd47d8a140b543e88'
            or sha(paired) != 'ed90b687af2f98104aa8ad3aae24d812fd1674fb791862f41df5b96f9a9d650e'):
        raise ValueError('historical evidence seal changed')
    args.out.mkdir(exist_ok=False)
    write(args.out/'registration.json', dict(protocol=read(PLAN), sources={
        p.relative_to(ROOT).as_posix(): sha(p) for p in (
            PLAN, Path(__file__).resolve(), Path(__file__).with_name('replay_m5_local_endpoint_v2.py'),
            *(ROOT/'scripts/vision'/f for f in ('m5_local_endpoint_v3.py', 'm5_local_endpoint_v2.py',
                                              'material_coordinate.py', 'cut_perception.py', 'row9_terminal.py')),
            original, paired)}))
    n, v = read(original)['cases']['nominal'], read(paired)
    optical = CONTACT/'nominal_optical.json', VIEW/'optical.json'
    if [sha(p) for p in optical] != [n['optical_sha256'], v['optical_sha256']]:
        raise ValueError('optical-only records changed')
    good, bad = map(read, optical)
    estimates = {x['tick']: x['estimate'] for x in good['exposure']}
    positives, controls = {}, {}
    for tick in (31, 32):
        row = next(r for r in n['entries'] if r['tick'] == tick)
        img, dep = (CONTACT/'nominal_frames'/f'{tick:03d}{s}' for s in ('.npz', '_depth.npy'))
        if (sha(img), sha(dep)) != (row['rgbd_sha256'], row['depth_sha256']):
            raise ValueError('nominal pixels changed')
        with np.load(img, allow_pickle=False) as f:
            positives[tick] = measure(f['rgb'], np.load(dep, allow_pickle=False), f['cam_R'],
                                      f['cam_t'], f['f'].item(), estimates[tick], sigma=0.)
    estimates = {x['exposure']: x['estimate'] for x in bad['entries']}
    for row in v['readings']:
        j = row['exposure']
        img = VIEW/f'view_{j}.npz'
        if sha(img) != row['image_sha256']:
            raise ValueError('same-view pixels changed')
        with np.load(img, allow_pickle=False) as f:
            controls[j] = measure(f['rgb'], f['observed_depth'], f['cam_R'],
                                  f['cam_t'], f['f'].item(), estimates[j], sigma=.0005)
    out = args.out/'optical.json'
    write(out, dict(nominal=positives, same_view=controls))
    nominal, view = CONTACT/'nominal.json', VIEW/'labels.json'
    if (sha(nominal) != read(CONTACT/'row9_decision.json')['cases']['nominal']['report_sha256']
            or sha(view) != read(VIEW/'decision.json')['labels_sha256']):
        raise ValueError('structural seals changed')
    r, label = map(read, (nominal, view))
    truth = {p['tick']: p['cut_length_m'] for p in r['observations']}
    if (r['run_id'] != good['run_id'] or label['run_id'] != bad['run_id'] or not label['strict']
            or any(abs(truth[tick]-.009) > 1e-12 for tick in positives)
            or abs(label['structural_length_m']-.008) > 1e-12):
        raise ValueError('structural checkpoints changed')
    a, b = ([x['status'] for x in rows.values()] for rows in (positives, controls))
    passed = a == ['ROW9_MATCH']*2 and b == ['BELOW']*2
    write(args.out/'decision.json', dict(optical_sha256=sha(out), actual9=a, actual8=b,
                                         passed=passed, authorizes_motion=False))
    print('actual 9:', a, 'actual 8:', b, 'passed:', passed, flush=True)
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
