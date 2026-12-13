"""Native follow-up with one oblique edge of the passive tip crossing the critical strip."""
from pathlib import Path
from unittest.mock import patch

import run_phase3_entrance_wall as entrance
from run_phase3_entrance_wall import ROOT, base, check, optics, pilot

SPEC = ROOT/'config/task/phase3_entrance_partial_v1.json'
VERIFIER = ROOT/'scripts/analysis/verify_phase3_entrance_partial.py'


def registration():
    batch = entrance.registration()
    plan = base.load(SPEC)
    check(optics.digest(batch) == plan['parent_registration_sha256']
          and plan['views'] == {'tip': [1145, 978]}
          and (plan['min_fraction'], plan['max_fraction']) == (.10, .90), 'changed partial protocol')
    # Preserve the original optics and support settings. Only the exposure list changes.
    spec = dict(batch['entrance'], id=plan['id'], views=plan['views'], protocol=plan['protocol'])
    paths = SPEC, Path(__file__), VERIFIER
    batch.update(stage=plan['id'], entrance=spec, partial=plan,
                 partial_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in paths})
    return batch


def worker(port, jobs):
    batch = registration()
    with patch.object(entrance, 'registration', return_value=batch):
        return entrance.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
