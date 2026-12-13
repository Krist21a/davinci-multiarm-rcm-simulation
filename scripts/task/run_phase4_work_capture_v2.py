"""Fresh P1 camera perturbations with the previously locked aperture calibration."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_work_capture as parent
from run_phase4_work_capture import ROOT, base, check, pilot
import phase4_optical_tip_v2 as detector

SPEC = ROOT/'config/task/phase4_work_capture_v2.json'
V1 = ROOT/'validation/task/phase4_work_transfer_v1'


def registration():
    spec = base.load(SPEC)
    check(base.sha256(V1/'summary.json') == spec['failure_sha256'] and not base.load(V1/'summary.json')['passed']
          and base.sha256(V1/'fit.json') == spec['fit_sha256'] and len(spec['yaw_deg']) == 8
          and set(spec['yaw_deg']) == {2.9, 3.1}, 'unregistered transfer revision')
    batch = parent.registration()
    old = list(batch['cases'])
    for key in ('probes','cases','placements','offsets'):
        batch[key] = {f'view_{i}':batch[key][k] for i,k in enumerate(old)}
    pins = batch['joint']['preload_sha256']
    batch['joint']['preload_sha256'] = {f'view_{i}':pins[k] for i,k in enumerate(old)}
    for i, job in enumerate(batch['probes'].values()):
        job.update(split='transfer', yaw_deg=spec['yaw_deg'][i], seed=spec['seed_base']+i)
    batch.update(stage=spec['id'], camera_transfer=spec)
    for path in (SPEC, Path(__file__), V1/'summary.json', V1/'fit.json', Path(detector.__file__),
                 Path(detector.first.__file__), ROOT/'scripts/analysis/phase4_work_transfer.py',
                 ROOT/'scripts/analysis/phase4_work_transfer_v2.py'):
        batch['acquisition_sources'][path.relative_to(ROOT).as_posix()] = base.sha256(path)
    return batch


class Trial(parent.WorkTrial):
    def __init__(self, w, plan, r):
        plan['views']['ecm_work'][0] = w.args.probe['yaw_deg']
        super().__init__(w, plan, r)


def worker(port, jobs):
    with patch.object(parent, 'WorkTrial', Trial):
        return parent.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
