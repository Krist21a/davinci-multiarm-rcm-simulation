"""Passive matched P1 triplets. Original four guarded strokes, no optical commands."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_fast_equivalence as fast
import run_phase4_work_capture as work
from run_phase4_work_capture import ROOT, base, check, pairs, pilot, sensor

ID = 'phase4_triplet_v1'
DATA = Path('F:/davinci_m5_learn')
OLD = DATA/'phase4_preflight_20261213/raw'
PRIOR = OLD/'phase4-plain01'
OUT, STAGE = DATA/ID, DATA/(ID+'_stage')
NAMES = [f'probe_{i}_{j}' for i in range(4) for j in range(2)]
SPEC = ROOT/'config/task'/(ID+'.json')


def registration():
    cfg = base.load(SPEC)
    batch = pairs.registration()
    prior = base.load(fast.P1)
    check(cfg['id'] == ID and cfg['wide'] == [1280,960,70] and cfg['seeds'] == [4149700,4149710]
          and base.sha256(fast.P1) == cfg['p1'] and prior['review_screen']
          and prior['registration_sha256'] == base.sha256(PRIOR/'registration.json')
          and batch == base.load(PRIOR/'registration.json') and list(batch['cases']) == NAMES
          and [r['name'] for r in prior['episodes']] == NAMES and len(prior['pairs']) == 4
          and all(r['matched'] for r in prior['pairs']), 'changed P1 pairs')
    for r in prior['episodes']:
        folder = PRIOR/r['name']
        check(base.sha256(folder/'result.json') == r['result_sha256']
              and base.sha256(folder/'run.json') == r['run_sha256'], 'changed P1 slot')
    batch.update(stage=ID, triplet=cfg, solver='original P1 Lua')
    files = (Path(__file__), SPEC, Path(fast.__file__), Path(work.__file__), Path(pilot.__file__),
             fast.P1)
    for path in files:
        batch['acquisition_sources'][path.relative_to(ROOT).as_posix()] = base.sha256(path)
    return batch


def paired(a):
    """Bind the two REVIEW shutters at unchanged time and pose. Keep the old RNG sequence."""
    primary = sensor.capture
    spec = base.load(SPEC)
    ordinal = NAMES.index(a.challenge)
    aux_rng, wide_rng = [np.random.default_rng(seed+ordinal) for seed in spec['seeds']]
    root = a.out
    extra = dict(captures={},scoring_sidecars={},pairs={})
    (root/'wide'/'scoring').mkdir(parents=True)

    def snap(trial, log, role, rng, plan):
        if role == 'work':
            return primary(trial, log, role, aux_rng if a.out == root/'aux' else rng, plan)
        p, w = trial.port, trial.w
        check(a is w.args and a.out == root and role == 'review' and p.closed() and p.safe()
              and w.far == .3 and w.audit_plain()['axis_spheres'] == 0, 'unconfirmed passive view')
        stamp, q, jaw = w.sim.getSimulationTime(), p.q().copy(), p.grip().copy()
        with patch.object(a, 'out', root/'wide'):
            wide = primary(trial, extra, role, wide_rng, dict(plan,views=dict(plan['views'],review=spec['wide'])))
        key = primary(trial, log, role, rng, plan)
        left, right = extra['captures'][wide], log['captures'][key]
        check(stamp == w.sim.getSimulationTime() == left['stamp'] == right['stamp']
              and all(left[k] == right[k] for k in ('cam_R','cam_t','closed','role'))
              and np.array_equal(q,p.q()) and np.array_equal(jaw,p.grip()) and p.safe() and p.closed(),
              'changed stationary REVIEW')
        extra['pairs'][wide] = key
        return key

    return snap, extra


def worker(port, jobs):
    results = {}
    for job in jobs:
        a = job[0]
        snap, extra = paired(a)
        try:
            with patch.object(sensor,'capture',snap):
                outcome = work.worker(port,[job])
        finally:
            base.write(a.out/'wide/wide.json',extra)
        results.update(outcome)
        check(outcome == {a.challenge:'completed'} and len(extra['pairs']) == 5,'incomplete triplet fixture')
    return results


if __name__ == '__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    check(args.out.resolve() == OUT.resolve() and args.stage_dir.resolve() == STAGE.resolve()
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free > (16 << 30),
          'expected fresh F drive directories and headroom')
    batch = registration()
    if args.check:
        print(batch['stage'],len(batch['cases']),flush=True)
    else:
        pilot.collect(args,batch,worker)
