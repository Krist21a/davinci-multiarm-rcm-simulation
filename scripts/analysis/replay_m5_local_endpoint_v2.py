"""Check the two sealed work positives and two same-view negatives, never actuate."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_near_lip import ROOT, read, sha, write
from m5_local_endpoint_v2 import measure

PLAN = ROOT/'config/task/m5_guarded_post_bite_v2.json'
CONTACT = ROOT/'validation/task/m5_row9_contact_dev_v1_1_capture'
VIEW = ROOT/'validation/task/m5_row9_view_dev_v1_capture'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    original = CONTACT/'row9_predictions.json'
    paired = VIEW/'predictions.json'
    if (sha(original) != 'ad0369f54702e8037327726b353a7df93571d25262a14bbbd47d8a140b543e88'
            or sha(paired) != 'ed90b687af2f98104aa8ad3aae24d812fd1674fb791862f41df5b96f9a9d650e'):
        raise ValueError('historical optical seals changed')
    out.mkdir(exist_ok=False)
    write(out/'registration.json', dict(protocol=read(PLAN), sources={
        x.relative_to(ROOT).as_posix(): sha(x) for x in (
            PLAN, Path(__file__).resolve(), ROOT/'scripts/vision/m5_local_endpoint_v2.py',
            ROOT/'scripts/vision/cut_perception.py', original, paired)}))
    nominal, same_view = [], []
    n = read(original)['cases']['nominal']
    for pin, record in ((n['optical_sha256'], CONTACT/'nominal_optical.json'),
                        (read(paired)['optical_sha256'], VIEW/'optical.json')):
        if sha(record) != pin:
            raise ValueError('optical run changed')
    estimates = {r['tick']: r['estimate'] for r in read(CONTACT/'nominal_optical.json')['exposure']}
    for tick in (31, 32):
        row = next(r for r in n['entries'] if r['tick'] == tick)
        img, dep = (CONTACT/'nominal_frames'/f'{tick:03d}{suffix}'
                    for suffix in ('.npz', '_depth.npy'))
        if sha(img) != row['rgbd_sha256'] or sha(dep) != row['depth_sha256']:
            raise ValueError('nominal frame hash changed')
        with np.load(img, allow_pickle=False) as f:
            pred = measure(f['rgb'], np.load(dep, allow_pickle=False), f['cam_R'], f['cam_t'],
                           f['f'].item(), estimates[tick])
        nominal.append(dict(tick=tick, **pred))
    view = read(VIEW/'optical.json')
    estimates = {r['exposure']: r['estimate'] for r in view['entries']}
    for row in read(paired)['readings']:
        j = row['exposure']
        img = VIEW/f'view_{j}.npz'
        if sha(img) != row['image_sha256']:
            raise ValueError('same-view frame hash changed')
        with np.load(img, allow_pickle=False) as f:
            pred = measure(f['rgb'], f['observed_depth'], f['cam_R'], f['cam_t'],
                           f['f'].item(), estimates[j])
        same_view.append(dict(exposure=j, **pred))
    sealed = out/'optical.json'
    write(sealed, dict(nominal=nominal, same_view=same_view))
    nominal_truth, view_truth = CONTACT/'nominal.json', VIEW/'labels.json'
    if (sha(nominal_truth) != read(CONTACT/'row9_decision.json')['cases']['nominal']['report_sha256']
            or sha(view_truth) != read(VIEW/'decision.json')['labels_sha256']):
        raise ValueError('structural seals changed')
    truth, label = read(nominal_truth), read(view_truth)
    lengths = {s['tick']: s['cut_length_m'] for s in truth['observations']}
    if (truth['run_id'] != n['run_id'] or label['run_id'] != view['run_id'] or not label['strict']
            or any(abs(lengths[r['tick']]-.009) > 1e-12 for r in nominal)
            or abs(label['structural_length_m']-.008) > 1e-12):
        raise ValueError('structural checkpoints changed')
    scores = dict(nominal_9=[r['status'] for r in nominal], same_view_8=[r['status'] for r in same_view])
    passed = scores == {'nominal_9': ['ROW9_MATCH']*2, 'same_view_8': ['BELOW']*2}
    write(out/'decision.json', dict(optical_sha256=sha(sealed), **scores,
                                    passed=passed, authorizes_motion=False))
    print(scores, 'passed:', passed, flush=True)
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
