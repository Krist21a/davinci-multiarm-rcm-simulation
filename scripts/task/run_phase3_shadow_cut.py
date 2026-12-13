"""One actual simulated bite per qualified rehearsal. Wall observation has no command path."""
from pathlib import Path
from unittest.mock import patch

import run_phase3_shadow_preview as rehearsal
from run_phase3_shadow_preview import ROOT, base, check, cut, live, native, optics, pilot, preview, trial
import verify_phase3_shadow_preview as guard

SPEC = ROOT/'config/task/phase3_shadow_cut_v1.json'
PREVIEWS = ROOT/'validation/task/phase3_shadow_preview_v1/summary.json'
VERIFIER = ROOT/'scripts/analysis/verify_phase3_shadow_cut.py'


def references(batch, spec):
    record = base.load(optics.verify(PREVIEWS, spec['rehearsal_sha256']))
    check(record['registration_sha256'] == optics.digest(batch)
          and record['sources'] == batch['shadow_sources'] and record['center_m'] == batch['center_m']
          and record['scheduled'] == len(batch['cases']) == 5
          and [r['name'] for r in record['cases']] == list(batch['cases']), 'rehearsal binding')
    eligible = []
    for row in record['cases']:
        ready = guard.eligible(row, batch['joint']['preload_sha256'][row['name']])
        check(ready == row['eligible'], 'changed rehearsal status')
        if ready:
            eligible.append(row)
    check(len(eligible) == record['qualified'] and [r['name'] for r in eligible] == spec['eligible'],
          'rehearsal cohort changed')
    return eligible


def registration():
    batch, plan = rehearsal.registration(), base.load(SPEC)
    refs = references(batch, plan)
    batch['schedule'] = list(batch['cases'])
    batch['cases'] = {r['name']: batch['cases'][r['name']] for r in refs}
    paths = (SPEC, PREVIEWS, Path(__file__), VERIFIER, Path(cut.__file__), Path(guard.__file__),
             Path(native.__file__), Path(native.split.__file__), Path(native.split.reader.__file__))
    batch.update(stage=plan['id'], shadow_cut=plan, cut_sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in paths})
    return batch, refs


def read_only(folder, name, meta):
    with preview.camera.file_for(folder, name, meta) as image:
        wall, _ = native.classify(image['rgb'], image['depth'], float(image['far']), False)
    return dict(frame_sha256=meta['sha256'], wall=wall)


class ShadowPort(cut.MatchedPort):
    def log_receipt(self, prior, val, n):
        # The original port always records the receipt first. Its return or
        # exception alone determines the FSM transition, including UNKNOWN.
        try:
            return super().log_receipt(prior, val, n)
        finally:
            phase = self.optics.phase
            try:
                log = read_only(self.optics.a.out, phase, self.report['captures'][phase])
            except Exception as exc:
                log = dict(error=str(exc))
            self.report.setdefault('wall_observations', {})[phase] = log


def worker(port, jobs):
    batch, refs = registration()
    check(base.sha256(jobs[0][0].out.parent/'registration.json') == optics.digest(batch)
          and all(a.challenge in batch['cases'] for a, *_ in jobs), 'unregistered shadow slot')
    with patch.object(cut, 'references', return_value=dict(cases=refs)), \
            patch.object(live, 'Port', ShadowPort), trial.calibration(batch['center_m']):
        return live.worker(port, jobs)


if __name__ == '__main__':
    args = pilot.parser().parse_args()
    plan, _ = registration()
    check(1 <= args.workers <= len(plan['cases']), 'worker without a qualified job')
    pilot.collect(args, plan, worker)
