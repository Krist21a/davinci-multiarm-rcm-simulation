"""A single first closure after an exact rehearsal match, then a closed review stop."""
from pathlib import Path

import run_phase3_marker_preview as trial
from run_phase3_marker_preview import ROOT, base, check, live, optics, pilot
import verify_phase3_marker_preview as preview

SPEC = ROOT/'config/task/phase3_marker_first_cut_v1.json'
PRIOR = ROOT/'validation/task/phase3_marker_preview_v1/summary.json'


def references():
    spec = base.load(SPEC)
    result = base.load(optics.verify(PRIOR, spec['preview_sha256']))
    check(result['qualified'] == len(result['cases']) == 2
          and result['verifier_sha256'] == base.sha256(Path(preview.__file__))
          and all(row['preview_qualified'] and row['stopped'] and not row['closures'] for row in result['cases']),
          'incomplete preview')
    return result


def registration():
    batch, result, spec = trial.registration(), references(), base.load(SPEC)
    check(result['registration_sha256'] == optics.digest(batch) and batch['center_m'] == result['center_m']
          and list(batch['cases']) == [row['name'] for row in result['cases']], 'preview mismatch')
    batch.update(stage=spec['id'], first_cut=spec, first_cut_sources={
        p.name: base.sha256(p) for p in (SPEC, PRIOR, Path(__file__))})
    return batch


def match(data, ref):
    fresh = data.get('fresh', {})
    check(data['slot'] == ref['name'] and list(data['captures']) == preview.STEPS
          and {k: m['sha256'] for k, m in data['captures'].items()} == ref['frames']
          and len(data['moves']) == 3 and optics.digest(data['moves']) == ref['moves_sha256']
          and fresh.get('room_mm', -1.) >= 0 and fresh.get('blade_deg', 180.) <= 5.,
          'first advance differs from the qualified rehearsal')


class MatchedPort(live.Port):
    def cut(self):
        check(self.closures == 0 and not self.closed() and self.safe(), 'invalid first closure')
        ref = next(c for c in references()['cases'] if c['name'] == self.report['slot'])
        match(self.report, ref)
        self.report['matched_preview'] = ref['run_sha256']
        return super().cut()


def worker(port, jobs):
    previous = live.Port
    try:
        live.Port = MatchedPort
        with trial.calibration(registration()['center_m']):
            return live.worker(port, jobs)
    finally:
        live.Port = previous


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
