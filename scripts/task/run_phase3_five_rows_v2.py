"""Five-row optical confirmation with an independent transverse wall witness."""
from pathlib import Path
from unittest.mock import patch

import run_phase3_five_rows as five
from run_phase3_five_rows import ROOT, align, base, check, live, optics, pilot, preview
import phase3_transverse_wall as wall

SPEC = ROOT/'config/task/phase3_five_rows_v2.json'
SCREEN = ROOT/'validation/task/phase3_transverse_wall_v1'


def registration():
    batch, refs = five.registration()
    spec = base.load(SPEC)
    ref = base.load(optics.verify(SCREEN/'summary.json', spec['wall_sha256']))
    reg = base.load(optics.verify(SCREEN/'registration.json', ref['registration_sha256']))
    for k, pin in reg['sources'].items():
        optics.verify(ROOT/k, pin)
    check(ref['passed'] and len(ref['trials']) == 3, 'failed screen')
    batch.update(stage=spec['id'], five_original=batch['five'], five=spec)
    for p in SPEC, Path(__file__), SCREEN/'summary.json', SCREEN/'registration.json':
        batch['five_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch, refs


class World(five.World):
    def propose(self, frame, limits, prefix, amount):
        allowed = self.io.report['clearances'][-1]['allowed_m']
        bounded = align.amount_from_frame(frame, self.model, prefix, allowed)
        check(abs(amount-bounded) < 1e-12, 'displacement differs from bounded scalar')
        return super().propose(frame, limits, prefix, bounded)


def worker(port, jobs):
    batch, refs = registration()
    check(optics.digest(batch) == base.sha256(jobs[0][0].out.parent/'registration.json'), 'batch drift')
    with patch.object(five, 'evaluate', wall.evaluate), preview.install(
            batch, refs, five.Port, World, five.receipt):
        return live.third.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration()[0], worker)
