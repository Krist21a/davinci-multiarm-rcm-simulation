"""Allow the accepted first receipt to return to ALIGN, then inhibit the second closure."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase3_first_confirmation as previous
from run_phase3_first_confirmation import ROOT, base, check, gate, live, optics, pilot, shadow, trial

joint = live.first
BaseWorld, BasePort = joint.optics.World, joint.JointPort
SPEC = ROOT/'config/task/phase3_second_preview_v1.json'
FIRST = ROOT/'validation/task/phase3_first_confirmation_v1/summary.json'
STOP = 'second closure inhibited'


def registration():
    plan = base.load(SPEC)
    doc = base.load(optics.verify(FIRST, plan['first_sha256']))
    batch, refs = previous.registration()
    check(doc['passed'] and doc['passed_pairs'] == 5 and doc['registration_sha256'] == optics.digest(batch)
          and not doc['further_motion_authorized'] and all(c['passed'] for c in doc['cases']), 'first gate')
    check(plan['cases'] == list(batch['cases'])[:2], 'changed schedule')
    batch['cases'] = {k: batch['cases'][k] for k in plan['cases']}
    batch.update(stage=plan['id'], study_second=plan, second_sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in (SPEC, FIRST, Path(__file__))})
    return batch, refs


class World(live.World):
    def solve(self, p, axis, opening):
        if self.io.closures:
            return BaseWorld.solve(self, p, axis, opening)
        return super().solve(p, axis, opening)

    def sweep_room(self, p):
        if self.io.closures:
            return BaseWorld.sweep_room(self, p)
        return super().sweep_room(p)


class Port(BasePort):
    def cut(self):
        check(not self.closures, STOP)
        check(not self.closed() and self.safe(), 'invalid first closure')
        ref = next(r for r in shadow.cut.references()['cases'] if r['name'] == self.report['slot'])
        shadow.cut.match(self.report, ref)
        self.report['matched_preview'] = ref['run_sha256']
        return super().cut()

    def log_receipt(self, prior, val, n):
        if self.closures:
            check(self.closures == 1 and gate.returned(self.report, self.optics.phase, self.closures, self.alt)
                  and self.stationary(), 'invalid first return')
        super().log_receipt(prior, val, n)
        if self.closures:
            check((prior, val, n) == (0, 'BELOW', 3), 'first optical review refused')


@contextmanager
def install(batch, refs, port_class, world_class, read):
    with patch.object(shadow.cut, 'references', return_value=dict(cases=refs)), \
            patch.object(gate.controller, 'receipt', read), patch.object(joint, 'JointPort', port_class), \
            patch.object(joint.optics, 'World', world_class), trial.calibration(batch['center_m']):
        yield


def worker(port, jobs):
    batch, refs = registration()
    check(optics.digest(batch) == base.sha256(jobs[0][0].out.parent/'registration.json'), 'batch drift')
    with install(batch, refs, Port, World, gate.receipt):
        return live.third.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration()[0], worker)
