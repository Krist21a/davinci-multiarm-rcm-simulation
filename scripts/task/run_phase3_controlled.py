"""Matched fixed and rate-limited bilateral feedback with guarded optical review."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from unittest.mock import patch

import run_phase3_approach as approach
from run_phase3_approach import ROOT, base, check, optics, path_reader, series
import phase3_wall_crease as crease

policy = series.pilot.parent.policy
original_limit = policy.step_limit
DIR = ROOT/'validation/task'


def bounded(normal, limited, resumed, support, request):
    rate = original_limit(normal, limited, resumed, support, request)
    return min(rate, .002) if request < 0 else rate


def registration(path):
    batch, refs = approach.registration(path)
    spec = batch['series']
    history = DIR/'phase3_approach_seven_v1/summary.json'
    prior = base.load(optics.verify(history, spec['prior_pair_sha256']))
    check(prior['confirmed'] == 0 and all(r['matched'] and r['triggers'] for r in prior['pairs'])
          and spec['unload_cap_mm'] == .002 and spec['modes'] == ['fixed', 'feedback'], 'wrong control policy')
    files = [Path(__file__), history, Path(policy.__file__), Path(crease.__file__)]
    for name, key in [('phase3_wall_crease_v1', 'crease_sha256'), ('phase3_reserve_third_v3', 'repeat_sha256')]:
        ref = DIR/name/'summary.json'
        record = base.load(optics.verify(ref, spec[key]))
        plan = ref.with_name('registration.json')
        reg = base.load(optics.verify(plan, record['registration_sha256']))
        files.extend([ref, plan])
        for k, pin in reg['sources'].items():
            optics.verify(ROOT/k, pin)
        check(record['passed'] if key == 'crease_sha256' else not record['passing'], 'changed screen')
    for item in files:
        batch['series_sources'][item.relative_to(ROOT).as_posix()] = base.sha256(item)
    return batch, refs


def worker(port, jobs):
    with patch.object(series, 'registration', registration), patch.object(series, 'World', approach.World), \
            patch.object(series.wall, 'transverse', path_reader.spanning_path), \
            patch.object(crease.split.diagnosis, 'fit', crease.fit), patch.object(policy, 'step_limit', bounded):
        return approach.prior.original_worker(port, jobs)


def launch(args, batch, mode):
    series.pilot.collect(args, dict(batch, mode=mode), worker)


def main():
    p = series.pilot.parser()
    p.add_argument('--protocol', type=Path, required=True)
    args = p.parse_args()
    batch, _ = registration(args.protocol)
    check(args.workers == 4 and args.port == 24780 and len(batch['cases']) == 2, 'four local instances required')
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    futures = []
    with ProcessPoolExecutor(2) as pool:
        for i, mode in enumerate(batch['series']['modes']):
            arm = copy(args)
            arm.workers, arm.port, arm.out = 2, args.port+2*i, args.out/mode
            futures.append(pool.submit(launch, arm, batch, mode))
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
