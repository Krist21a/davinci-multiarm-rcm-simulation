"""Run the two registered two-case arms concurrently on four dedicated local ports."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import run_phase3_approach as approach
from run_phase3_approach import base, check, series


def launch(args, batch, mode):
    series.pilot.collect(args, dict(batch, mode=mode), approach.worker)


def main():
    p = series.pilot.parser()
    p.add_argument('--protocol', type=Path, required=True)
    args = p.parse_args()
    batch, _ = approach.registration(args.protocol)
    plan = batch['series']
    check(args.workers == 4 and args.port == 24780 and plan['modes'] == ['fixed', 'feedback']
          and len(batch['cases']) == 2 and plan['launcher_sha256'] == base.sha256(Path(__file__)),
          'unregistered paired launcher')
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    futures = []
    with ProcessPoolExecutor(2) as pool:
        for i, mode in enumerate(plan['modes']):
            arm = copy(args)
            arm.workers, arm.port, arm.out = 2, args.port+2*i, args.out/mode
            futures.append(pool.submit(launch, arm, batch, mode))
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
