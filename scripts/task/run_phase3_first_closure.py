"""Fresh first-closure test of the screened midpoint command, with a mandatory stop."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

import run_phase3_bilateral_vision_v3 as third
from run_phase3_bilateral_vision_v3 import ROOT, base, check, first, optics, pilot
import phase3_midpoint as midpoint
from phase3_midpoint import camera, cut, reader

SPEC = ROOT/'config/task/phase3_first_closure_v1.json'
PROOF = ROOT/'validation/task/phase3_midpoint_v1'


def registration():
    batch, spec = third.registration(), base.load(SPEC)
    check(optics.digest(batch) == spec['source_registration_sha256'], 'v3 drift')
    ref = base.load(optics.verify(PROOF/'summary.json', spec['midpoint_sha256']))
    pins = base.load(optics.verify(PROOF/'registration.json', spec['midpoint_registration_sha256']))
    check(ref['qualified'] == len(ref['cases']) == 4 and ref['distinct_images'] == 2
          and ref['registration_sha256'] == spec['midpoint_registration_sha256']
          and all(r['qualified'] and r['exact_three'] for r in ref['cases']), 'missing offline qualification')
    for name, pin in pins['sources'].items():
        check(any(f.is_file() and base.sha256(f) == pin for f in
                  (ROOT/d/name for d in ('scripts/analysis', 'scripts/vision', 'src/tissue', 'config/task'))),
              'changed midpoint inputs: '+name)
    batch.update(mode='fixed', stage='first_closure', pilot_spec=spec,
                 pilot_sources={p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


def fresh_check(frame, work, fk):
    solution, _, _ = reader._solve_work(frame['rgb'], frame['depth'], focal=float(frame['focal']),
                                        far=float(frame['far']), sigma=0., prefix_mm=0, goal_mm=9)
    check(solution is not None and 3 in solution[3], 'missing protected row in open exposure')
    chart, _, _, pairs = solution
    view, origin = frame['cam_R'], frame['cam_t']
    direction = work['axis']
    rotation = np.column_stack((work['hinge'], np.cross(work['jaw'], work['hinge']), work['jaw']))
    bound = max(camera.parent.v7.sweep_projection(rotation@p, camera.parent.v7.unit(rotation@h),
                                                 np.zeros(3), direction) for p, h in fk.blade_local())
    room = min(float((view@p+origin-work['tip'])@direction)
               - optics.optics.pixel_reserve(replace(chart, limit=p), float(frame['focal'])) for p in pairs[3])
    blade = camera.parent.v7.unit(-rotation@fk.blade_local()[0][0])
    return dict(room_mm=float(1000*(room-bound-.0003)-camera.LIMIT),
                blade_deg=float(np.degrees(np.arccos(np.clip(blade@direction, -1., 1.)))))


class World(optics.World):
    def solve(self, p, axis, opening):
        q = super().solve(p, axis, opening)
        r = self.io.report
        if not r['clearances']:
            return q
        check(len(r['clearances']) == 1 and self.io.closed() and self.io.optics.phase == '004_work',
              'unexpected planning frame')
        with camera.file_for(self.io.optics.a.out, '004_work', r['captures']['004_work']) as frame:
            check(np.array_equal(frame['q'], self.q()), 'planning pose changed')
            target, info = midpoint.centered(frame, self.model, np.asarray(self.io.limits()))
        start = self.model.pose(self.q())[:, 3]
        r['midpoint'] = info
        check(info['bisector']['admissible'] and info['advance_mm'] <= 1000*np.linalg.norm(p-start),
              'midpoint exceeds current advance or alignment envelope')
        return target

    def sweep_room(self, p):
        space = super().sweep_room(p)
        if not self.io.closed():
            r = self.io.report
            check(self.io.optics.phase == '005_work' and not self.io.closures, 'unexpected open exposure')
            with camera.file_for(self.io.optics.a.out, '005_work', r['captures']['005_work']) as frame:
                check(np.array_equal(frame['q'], self.q()), 'open pose changed')
                r['fresh'] = fresh_check(frame, dict(tip=p.tip, axis=p.chart.direction,
                                                   jaw=p.jaw, hinge=p.hinge), self.model)
            check(r['fresh']['blade_deg'] <= 5. and r['fresh']['room_mm'] >= 0, 'protected row or blade veto')
        return space


class FirstReview(Exception):
    """Stop the parent FSM before any new alignment or withdrawal."""


class Port(first.JointPort):
    def verb(self, value):
        check(self.closures == 0, 'single closure budget')
        return super().verb(value)

    def log_receipt(self, prior, val, n):
        super().log_receipt(prior, val, n)
        if self.closures:
            check(self.stationary() and not self.alt and (prior, val, n) == (0, 'BELOW', 3),
                  'first optical review refused')
            raise FirstReview()


class Trial(first.JointTrial):
    def handoff(self, data):
        w = self.w
        nodes, tcp = zip(*self.raw)
        pin = first.digest(nodes, tcp, w.u, w.v, 128)
        self.r['preload_sha256'] = pin
        check(len(self.raw) == 128 and pin == self.r['expected_preload'] and self.port.ready()
              and self.port.safe(), 'first-closure preload refused')
        ready = np.asarray(self.plan['fixture_geometry']['ready_q'])
        data.update(ready_q=ready.tolist(), uncut_sha256=base.sha256(w.args.out/'uncut.json'),
                    truth_at_handoff=deepcopy(w.truth.reads_by_purpose))
        self.port = Port(w, w.args, self.plan, data, ready, self.port.baseline, None,
                         {a: np.asarray(w.target_of(a)) for a in cut.SIDES})
        self.port.support = self
        self.phase('optical')
        w.on_step = self.watch
        fsm = first.visual.old.FSM(World(self.port, 9, w.args.model, sigma=0.))
        try:
            fsm.run()
            raise ValueError(fsm.reason or 'missing first review')
        except FirstReview:
            check(self.port.closures == 1 and self.port.safe()
                  and cut.exact_endpoint(self.r['checkpoints']['hold_1']['edges'], 3), 'structural refusal')
            self.phase('complete')
        finally:
            w.on_step = None
            data.update(state=fsm.state, reason=fsm.reason, closures=self.port.closures,
                        closed=self.port.closed(), ready=self.port.ready(), q=self.port.q().tolist(),
                        truth_at_stop=deepcopy(w.truth.reads_by_purpose))


def worker(port, jobs):
    original = first.JointTrial
    try:
        first.JointTrial = Trial
        return third.worker(port, jobs)
    finally:
        first.JointTrial = original


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
