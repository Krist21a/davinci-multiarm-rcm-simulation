"""Paired development-only check of the final unloading command after row 7."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run_bilateral_continuous_v1 as parent
from run_bilateral_continuous_v1 import ROOT, base, check, live

PILOT = ROOT/'validation/task/bilateral_continuous_v1/pilot.json'
NEGATIVE = 't70_f90_d360_minus'
POSITIVE = 't70_f90_d360_plus'
SPEC = dict(id='bilateral_last_unload_v1', step=354, cap_mm=.005,
            protocol=[
                'Exploratory matched development test, separate from the continuous screen. No holdout use. '
                'Do not replace the failed primary result. Launch a fresh nominal, an unchanged negative '
                'control and both signs of the 0.70 mm, friction 0.90, entry 3.60 mm disturbance.',
                'Change only the unloading rate at the last review tick 28 after row 7, ordinary step 354, '
                'with the cutter closed and parked and a verified intervention finished. Cap the magnitude '
                'of a negative request at 0.005 mm within the parent envelope. No extra delay or retargeting. '
                'Keep every safety and evidence gate, 0.050 mm target bounds, one regrasp and all budgets.',
                'Verify nominal and unchanged stop trajectories, matched node and tool trajectories through '
                'step 354 for each direction, all paired corrections and the registered terminal condition. '
                'Require both modified directions to pass the continuous two-arm criterion, four cuts, '
                '18 edge losses, feedback and release. A single early stop fails the exploratory target.'
            ])


def manifest():
    batch = parent.manifest(PILOT)
    batch['comparison_registration'] = parent.digest(batch)
    batch['diagnostic'] = SPEC
    batch['diagnostic_sha256'] = base.sha256(Path(__file__))
    batch['cases'] = {name:batch['cases'][source] for name,source in
                      [('nominal','nominal'),('unchanged',NEGATIVE),(NEGATIVE,NEGATIVE),(POSITIVE,POSITIVE)]}
    batch['offsets'] = {k:batch['offsets'][NEGATIVE] for k in batch['cases']}
    return batch


class LimitedTrial(parent.Trial):
    def update(self, frame):
        original = self.cfg
        if (self.port.closures == 3 and self.tick == 28 and self.r['events'] and self.r['events'][-1]['resumed']
                and frame['strain']-original['target'] > original['deadband']):
            check(len(self.r['tracking']) == SPEC['step'], 'wrong review')
            self.cfg = dict(original, max_step_mm=SPEC['cap_mm'])
        try:
            super().update(frame)
        finally:
            self.cfg = original


def worker(port, job, limited):
    # Each child owns just one simulator. Bind the trial subclass in that child
    # only, preserving the pinned parent's launcher, refusal handling and logs.
    original = parent.Trial
    try:
        if limited:
            parent.Trial = LimitedTrial
        return parent.worker(port, [job])
    finally:
        parent.Trial = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24780)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ports = range(24780,24784)
    check(args.host == '127.0.0.1' and args.port == 24780 and args.launch_simulator.is_file()
          and str(args.stage_dir.resolve()).isascii(), 'local diagnostic settings required')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0,20)), 'port occupied')
    batch = manifest()
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    jobs = [parent.prepare(args, name, batch) for name in batch['cases']]
    with ProcessPoolExecutor(4) as pool:
        results = [pool.submit(worker,p,job,name in (NEGATIVE,POSITIVE))
                   for p,job,name in zip(ports,jobs,batch['cases'],strict=True)]
        outcomes = {n:v for result in results for n,v in result.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == batch['cases'].keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete collection')


if __name__ == '__main__':
    main()
