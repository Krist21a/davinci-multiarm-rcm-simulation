"""Separately registered veto of a fourth advance after a transient target excursion."""
from pathlib import Path

import numpy as np

import run_bilateral_reserve_v1 as study
from run_bilateral_reserve_v1 import base, check, parent, pilot, prior

STRESS = study.RESULT.with_name('stress.json')
PATHS = study.RESULT.with_name('path.json')
NAMES = ('near_e_plus', 'near_e_minus', 'near_f_plus', 'near_f_minus')


def manifest():
    batch = study.manifest(study.RESULT)
    check(base.sha256(STRESS) == '874aca6cef6f0ff8e80a2c439ac10dbcfe7db3c16ae3f97f4a0e771b3003f815'
          and base.sha256(PATHS) == '00c702d7df0b918b45c411432212454909da00a4ab0dba9ceac77d2d4bd2b0f8'
          and parent.digest(batch) == base.load(STRESS)['batch_sha256'], 'different source study')
    for field in ('cases', 'placements', 'offsets'):
        batch[field] = {n: batch[field][n] for n in NAMES}
    batch.update(stage='approach_guard', guard=dict(
        id='bilateral_reserve_guard_v1', script_sha256=base.sha256(Path(__file__)),
        stress_sha256=base.sha256(STRESS), paths_sha256=base.sha256(PATHS),
        threshold_mm=.050, reference_step=356, last_step=374,
        protocol=[
            'Separate diagnostic replays of all four near cases. No new candidate ranking or fresh validation.',
            'At the end of the existing opening observation veto advance if any fourth alignment observation '
            'reached 0.050 mm from the review end. Only use the existing recorded material samples for a veto.',
            'Require exact material and grasper prefix identity through step 374, together with unchanged '
            'preparation, alarm, review decisions, cutter moves, cuts and damage up to the decision.',
            'Both crossing cases must refuse before advance, with three closures, no release and row 7 intact '
            'as the final cut frontier. Both clear cases must reproduce entire original trajectories and release. '
            'Retain all four results including any unexpected failure. Preserve all limits and budgets.']))
    return batch


def observation(points):
    points = np.asarray(points)
    check(points.shape == (19, 3) and np.isfinite(points).all(), 'incomplete fourth observation')
    distance = np.linalg.norm(points-points[0], axis=1)*1000
    breached = np.flatnonzero(distance >= .050)
    return dict(first_step=356+int(breached[0]) if len(breached) else None,
                peak_mm=float(distance.max()), final_mm=float(distance[-1]), veto=bool(len(breached)))


class Trial(study.Trial):
    def track(self):
        super().track()
        if self.r['phase'] != 'align_9' or self.tick != 18:
            return
        check(len(self.r['tracking']) == 374 and self.port.closures == 3
              and [s['stage'] for s in self.r['monitor'][-19:]] == ['active']*19
              and [s['phase'] for s in self.r['tracking'][-19:]] == ['review_7']+['align_9']*18,
              'incomplete fourth alignment history')
        points = [(xyz[8, 11]+xyz[9, 12])/2-.0001*self.w.v for xyz, _ in self.raw[-19:]]
        self.r['approach_guard'] = result = observation(points)
        check(not result['veto'], 'fourth alignment exceeded drift limit')


def worker(port, jobs):
    cls, endpoint = parent.Trial, prior.previous.endpoint
    try:
        parent.Trial, prior.previous.endpoint = Trial, prior.endpoint
        return parent.worker(port, jobs)
    finally:
        parent.Trial, prior.previous.endpoint = cls, endpoint


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), worker)
