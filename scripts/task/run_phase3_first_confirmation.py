"""Exercise one actual bite per fresh run and stop after the primary optical decision."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase3_first_receipt as gate
from phase3_first_receipt import live, shadow, check
from run_phase3_shadow_cut import ROOT, base, optics, pilot, trial
import replay_phase3_first_receipt as replay
import run_phase3_entrance_wall as entrance

SPEC = ROOT/'config/task/phase3_first_confirmation_v1.json'
REPLAY = ROOT/'validation/task/phase3_first_receipt_v1/summary.json'
VERIFIER = ROOT/'scripts/analysis/verify_phase3_first_confirmation.py'


def qualified(doc, plan):
    rows = doc['cases']
    stats = replay.totals(rows)
    return (doc['registration_sha256'] == optics.digest(plan) and doc['sources'] == plan['sources']
            and not doc['controller_authorized'] and stats == dict(scheduled=85, confirmed=15, refused=70,
                                                                  failed=0, passed=True)
            and all(doc[k] == value for k, value in stats.items())
            and all(all(r[k] == v for k, v in slot.items()) for r, slot in zip(rows, plan['schedule'], strict=True)))


def registration():
    spec = base.load(SPEC)
    plan = replay.registration()
    check(qualified(base.load(optics.verify(REPLAY, spec['replay_sha256'])), plan), 'unqualified receipt')
    batch, refs = shadow.registration()
    check(optics.digest(batch) == plan['registrations']['bite']
          and list(batch['cases']) == spec['preparations'] and spec['arms'] == ['clear', 'tip']
          and 'prepareWallControl' not in live.first.overlay()+live.third.renderer(), 'unexpected live schedule')
    tip = replay.shifted.run.registration()
    check(optics.digest(tip) == plan['registrations']['partial'], 'different visibility control')
    paths = [SPEC, REPLAY, Path(__file__), VERIFIER, Path(entrance.__file__), Path(replay.__file__),
             Path(gate.__file__), Path(replay.full.__file__), Path(replay.shifted.__file__),
             Path(shadow.preview.camera.__file__), Path(replay.shifted.run.__file__),
             Path(entrance.shadow_audit.first.__file__), Path(entrance.shadow_audit.first.preview.__file__),
             Path(entrance.shadow_audit.__file__)]
    batch.update(stage=spec['id'], confirmation=spec, tip=tip['entrance'], visibility=tip['partial'],
                 confirmation_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in paths})
    return batch, refs


class TipPort(gate.FirstPort):
    def capture(self, narrow):
        if not narrow or not self.closures:
            return super().capture(narrow)
        check(self.closures == 1 and self.optics.tick == 5 and self.stationary() and not self.alt,
              'invalid tip challenge')
        w = self.w
        spec = base.load(w.args.out.parent/'registration.json')['tip']
        before = w.sim.getSimulationTime()
        q = self.q().copy()
        vertices, faces, *_ = w.sim.getShapeMesh(w.by[spec['mesh']])
        with entrance.foreground(w, spec, 'tip', np.asarray(vertices).reshape(-1, 3), faces):
            frame = super().capture(narrow)
        check(before == w.sim.getSimulationTime() and np.array_equal(q, self.q()) and self.stationary(),
              'motion during tip challenge')
        self.report['tip_exposure'] = dict(tick=frame.tick, stamp=before)
        return frame


def worker(port, jobs):
    batch, refs = registration()
    path = jobs[0][0].out.parent/'registration.json'
    arm = base.load(path)['arm']
    check(arm in batch['confirmation']['arms'] and base.sha256(path) == optics.digest(dict(batch, arm=arm))
          and all(a.out.parent == path.parent and a.challenge in batch['cases'] for a, *_ in jobs),
          'different arm registration')
    with gate.installed(), patch.object(live, 'Port', TipPort if arm == 'tip' else gate.FirstPort), \
            patch.object(gate.cut, 'references', return_value=dict(cases=refs)), trial.calibration(batch['center_m']):
        return live.worker(port, jobs)


if __name__ == '__main__':
    args = pilot.parser().parse_args()
    batch, _ = registration()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    base.write(root/'registration.json', batch)
    for arm in batch['confirmation']['arms']:
        args.out = root/arm
        pilot.collect(args, dict(batch, arm=arm), worker)
