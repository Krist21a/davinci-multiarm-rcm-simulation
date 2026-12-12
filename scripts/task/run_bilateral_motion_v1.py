"""Three-arm motion screen with bounded unloading after a measured grip correction."""
from pathlib import Path

import numpy as np

import run_bilateral_transfer_v1 as transfer
from run_bilateral_transfer_v1 import base, check, guard, parent, pilot, prior, study

SPEC = study.ROOT/'config/task/bilateral_motion_v1.json'
RESULT = study.ROOT/'validation/task/bilateral_motion_v1/summary.json'


def manifest():
    spec = base.load(SPEC)
    batch = transfer.manifest()
    proof = base.load(transfer.RESULT)
    check(base.sha256(transfer.RESULT) == spec['transfer_sha256'] and proof['evidence_verified']
          and proof['target_met'] and proof['batch_sha256'] == parent.digest(batch)
          and proof['verifier_sha256'] == spec['transfer_verifier_sha256'], 'unqualified transfer')
    names = spec['cases']
    check(len(names) == len(set(names)) == 16 and set(names) == set(spec['controls']) |
          {pair+'_'+s for pair in spec['groups'] for s in ('plus', 'minus')}, 'incomplete pairs')
    stress, development = study.manifest(study.RESULT), study.manifest()
    for key in ('cases', 'offsets', 'placements'):
        batch[key] = {n: stress[key][n] if n in stress[key] else development[key]['reserve_'+n] for n in names}
    check(spec['unload_mm'] == {'22': .0125, '25': .005, '28': .005}, 'unregistered taper')
    batch.update(stage='motion', motion=spec, motion_pins={p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


def limit(corrected, closures, tick, pull, strain, cfg):
    check(np.isfinite([pull, strain]).all() and 0 <= pull <= .2, 'invalid feedback')
    ceiling = cfg['max_step_mm']
    if (corrected and closures == 3 and pull <= .100 and strain-cfg['target'] > cfg['deadband']):
        ceiling = min(ceiling, {22: .0125, 25: .005, 28: .005}.get(tick, ceiling))
    return ceiling


class Trial(transfer.Trial):
    def update(self, frame):
        cfg = self.cfg
        value = limit(bool(self.log['actions']), self.port.closures, self.tick, self.pull, frame['strain'], cfg)
        self.cfg = dict(cfg, max_step_mm=value)
        try:
            super().update(frame)
        finally:
            self.cfg = cfg
        self.r['decisions'][-1]['taper_mm'] = value


def worker(port, jobs):
    cls, fn = parent.Trial, prior.previous.endpoint
    try:
        parent.Trial, prior.previous.endpoint = Trial, prior.endpoint
        return parent.worker(port, jobs)
    finally:
        parent.Trial, prior.previous.endpoint = cls, fn


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), worker)
