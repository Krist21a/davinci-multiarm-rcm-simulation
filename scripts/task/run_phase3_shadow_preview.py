"""No-closure rehearsal for the first-bite shadow study on the five native preparations."""
from pathlib import Path
from unittest.mock import patch

import run_phase3_marker_first_cut as cut
from run_phase3_marker_first_cut import ROOT, base, check, live, optics, pilot, preview, trial
import verify_phase3_native_wall as native

SPEC = ROOT/'config/task/phase3_shadow_preview_v1.json'
NATIVE = ROOT/'validation/task/phase3_native_wall_v1/summary.json'
VERIFIER = ROOT/'scripts/analysis/verify_phase3_shadow_preview.py'


def native_controls(spec):
    doc = base.load(optics.verify(NATIVE, spec['native_sha256']))
    batch = native.native.registration()
    names = list(batch['native']['preloads'])
    check(doc['registration_sha256'] == optics.digest(batch) and doc['protocol'] == batch['native']
          and names == spec['preparations'] and len(names) == 5
          and [c['name'] for c in doc['cases']] == list(batch['slots'])
          and all(doc[k] == v for k, v in native.totals(doc['cases']).items())
          and doc['passed'] and not doc['controller_authorized'] and doc['accepted'] == 5
          and doc['false_accepts'] == 0 and doc['refused_ablations'] == 15, 'native controls drift')
    return batch


def registration():
    spec = base.load(SPEC)
    controls = native_controls(spec)
    batch = trial.registration()
    check(optics.digest(batch) == spec['preview_registration_sha256']
          and batch['center_m'] == controls['center_m'], 'first-closure setup changed')
    names = spec['preparations']
    # Reuse only grip inputs. No control mask or fixture enters the simulator.
    for key in ('cases', 'offsets', 'placements'):
        batch[key] = {name: controls[key][name+'_000'] for name in names}
    files = [SPEC, Path(__file__), VERIFIER, Path(preview.__file__), Path(native.__file__),
             Path(live.__file__), Path(live.first.__file__), Path(pilot.__file__)]
    batch.update(stage=spec['id'], profile='shadow', calibrated_preview=batch['preview'], preview=spec,
                 joint=dict(view='center_3', preload_sha256=controls['native']['preloads']),
                 shadow_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files})
    return batch


def worker(port, jobs):
    batch = base.load(jobs[0][0].out.parent/'registration.json')
    check(batch == registration(), 'changed no-closure registration')
    with patch.object(live, 'Port', trial.NoClosure), trial.calibration(batch['center_m']):
        return live.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
