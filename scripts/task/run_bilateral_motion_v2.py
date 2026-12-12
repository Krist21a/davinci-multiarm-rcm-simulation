"""Motion v2: a bounded fourth-cut refresh using the last two measured displacements."""
from pathlib import Path

import numpy as np

import run_bilateral_motion_v1 as motion
from run_bilateral_motion_v1 import base, check, parent, pilot, prior, study

SPEC = study.ROOT/'config/task/bilateral_motion_v2.json'
RESULT = study.ROOT/'validation/task/bilateral_motion_v2/summary.json'


def manifest():
    spec = base.load(SPEC)
    batch = motion.manifest()
    ref = base.load(motion.RESULT)
    check(base.sha256(motion.RESULT) == spec['v1_sha256'] and ref['evidence_verified']
          and parent.digest(batch) == ref['batch_sha256']
          and spec['v1_verifier_sha256'] == ref['verifier_sha256'], 'motion v1 drift')
    batch.update(stage='refresh', refresh=spec,
                 refresh_pins={p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


def refresh(first, earlier, before, after, v, limit):
    target, record = prior.endpoint(first, before, after, v, limit)
    check(earlier.shape == (3,) and np.isfinite(earlier).all() and limit == 2., 'invalid previous sample')
    old_move, move = before-earlier, after-before
    now = after-first
    length = np.linalg.norm(now)
    if (not record['refreshed'] and not record.get('returning')
            and old_move@move > 0 and np.linalg.norm(move) > np.linalg.norm(old_move)
            and length > np.linalg.norm(before-first) and now@move > 0):
        start = first-.001*limit*v
        step = first+now*min(1., .0000125/length)-start
        target = start+step*min(1., .002/np.linalg.norm(step))
        check(step@v > 0 and np.linalg.norm(target-first) <= .0000125+1e-12
              and np.linalg.norm(target-after) < .00005, 'bounded refresh refused')
        record.update(refreshed=True, outward=True, target_m=target.tolist())
    return target, record


class Trial(motion.Trial):
    def endpoint(self, first, before, after, v, limit):
        check(self.port.closures == 3 and len(self.r['tracking']) == 374
              and not self.r['approach_guard']['veto'], 'unexpected fourth observation')
        nodes = self.raw[-7][0]
        previous = (nodes[8, 11]+nodes[9, 12])/2-.0001*v
        return refresh(first, previous, before, after, v, limit)

    def cut(self):
        # The inherited cutter resolves this hook only for the fourth opening.
        saved = prior.previous.endpoint
        try:
            prior.previous.endpoint = self.endpoint
            return super().cut()
        finally:
            prior.previous.endpoint = saved


def worker(port, jobs):
    cls = parent.Trial
    try:
        parent.Trial = Trial
        return parent.worker(port, jobs)
    finally:
        parent.Trial = cls


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), worker)
