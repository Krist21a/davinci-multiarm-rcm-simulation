"""Native, paired P1 replay with the numerically tested optional projection loop."""
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import numpy as np

import phase4_projection as kernel
import run_phase4_plain_pairs as pairs
from run_phase4_plain_pairs import ROOT, base, check, pilot, plain

SPEC = ROOT/'config/task/phase4_fast_equivalence_v1.json'
BUILD = ROOT/'validation/task/phase4_projection_v1'
P1 = ROOT/'validation/task/phase4_plain_read_v1/summary.json'


def approved(directory):
    summary = base.load(BUILD/'summary.json')
    plan = base.load(BUILD/'registration.json')
    check(summary['exact'] and summary['checked_steps'] == 48 and summary['callbacks'] == 576
          and summary['registration_sha256'] == base.sha256(BUILD/'registration.json')
          and all(base.sha256(ROOT/name) == pin for name, pin in plan['sources'].items())
          and summary == base.load(directory/'summary.json') and plan == base.load(directory/'registration.json')
          and summary['dll_sha256'] == base.sha256(directory/kernel.DLL), 'unverified projection binary')
    return summary


def registration(directory):
    spec = base.load(SPEC)
    batch = pairs.registration()
    previous = base.load(P1)
    names = spec['names']
    check(base.sha256(P1) == spec['p1_sha256'] and previous['review_screen']
          and {batch['probes'][n]['band'] for n in names} == set(plain.BANDS)
          and len(names) == 4, 'unqualified comparison')
    for k in ('cases','probes','offsets','placements'):
        batch[k] = {n:batch[k][n] for n in names}
    batch.update(stage=spec['id'], compare=spec, build=approved(directory))
    for p in [SPEC, P1, Path(__file__), ROOT/'scripts/analysis/verify_phase4_fast_equivalence.py',
              BUILD/'registration.json', BUILD/'summary.json']:
        batch['acquisition_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch


class FastWorld(plain.PlainWorld):
    def start(self):
        native = plain.stage
        source = self.args.build/kernel.DLL
        path = (self.args.stage_dir/kernel.DLL).resolve()
        check(not path.exists(), 'unexpected plugin file')
        shutil.copyfile(source, path)
        check(approved(self.args.build)['dll_sha256'] == base.sha256(path), 'staging drift')

        def fast(code, specimen):
            return kernel.stage(native(code, specimen), path)

        with patch.object(plain, 'stage', fast):
            super().start()


def worker(port, jobs):
    t = perf_counter()
    capture = pairs.sensor.capture
    plan = base.load(SPEC)
    require_single = len(jobs) == 1
    check(require_single, 'one worker per replay')
    a = jobs[0][0]
    rng_wide = np.random.default_rng(plan['wide']['seed_base']+plan['names'].index(a.challenge))
    wide = dict(captures={}, scoring_sidecars={})
    folder = a.out/'wide'
    (folder/'scoring').mkdir(parents=True)

    def both(trial, log, role, rng, spec):
        key = capture(trial, log, role, rng, spec)
        if role == 'review':
            views = dict(spec['views'], review=plan['wide']['review'])
            with patch.object(trial.w.args, 'out', folder):
                other = capture(trial, wide, role, rng_wide, dict(spec, views=views))
            check(wide['captures'][other]['stamp'] == log['captures'][key]['stamp'],
                  'wide shutter advanced simulation')
        return key

    with patch.object(plain, 'PlainWorld', FastWorld), patch.object(pairs.sensor, 'capture', both):
        result = pairs.worker(port, jobs)
    base.write(folder/'wide.json', wide)
    print('worker elapsed', port, perf_counter()-t, flush=True)
    return result


if __name__ == '__main__':
    p = pilot.parser()
    p.add_argument('--build', type=Path, required=True)
    args = p.parse_args()
    pilot.collect(args, registration(args.build), worker)
