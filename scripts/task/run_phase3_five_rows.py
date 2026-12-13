"""Second closed-loop bite followed by a third work rehearsal, without a third closure."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage

import run_phase3_second_preview as preview
from run_phase3_second_preview import ROOT, base, check, gate, joint, live, optics, pilot, shadow
import phase3_series_alignment as align

SPEC = ROOT/'config/task/phase3_five_rows_v1.json'
ALIGN = ROOT/'validation/task/phase3_series_alignment_v1'
STOP = 'third closure inhibited'
split = shadow.native.split
reader = split.reader


def registration():
    batch, refs = preview.registration()
    spec = base.load(SPEC)
    plan = base.load(optics.verify(ALIGN/'registration.json', spec['alignment_registration_sha256']))
    result = base.load(optics.verify(ALIGN/'summary.json', spec['alignment_sha256']))
    for k, pin in plan['sources'].items():
        optics.verify(ROOT/k, pin)
    check(result['selected'] == result['passing'][0] == [4.5, .3]
          and result['registration_sha256'] == spec['alignment_registration_sha256']
          and list(batch['cases']) == [r['name'] for r in result['cases']], 'alignment drift')
    selected = {}
    for case in result['cases']:
        best = next(c for c in case['candidates'] if [c['angle_deg'], c['fraction']] == result['selected'])
        check(best['exact'] and best['alignment']['admissible'], 'invalid development plan')
        selected[case['name']] = best['q']
    batch.update(stage=spec['id'], five=spec, selected=result['selected'], second_targets=selected,
                 five_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch, refs


def evaluate(rgb, depth, far, target):
    check(target in (5, 7, 9) and rgb.shape == (1920, 2560, 3) and rgb.dtype == np.uint8
          and depth.shape == rgb.shape[:2] and depth.dtype.kind == 'f' and np.isfinite(far) and far > 0,
          'unexpected review format')
    rgb, depth = split.screen.crop(rgb, depth)
    bank, valid, banks, owner = reader.grid(rgb, depth, far)
    cap, face = reader.strips.decode(rgb)
    rows, masks = zip(*(split.row_evidence(j, rgb, depth, bank, cap, face, valid, banks, owner)
                        for j in range(target+2)), strict=True)
    labels, _ = ndimage.label(np.logical_or.reduce(masks[:target]))
    common = set.intersection(*(set(np.unique(labels[m]))-{0} for m in masks[:target]))
    states = [r['status'] for r in rows]
    return dict(states=states, rows=list(rows), continuous=bool(common),
                candidate=bool(common and states == ['OPEN']*target+['INTACT']*2))


def receipt(frame, prior, sigma):
    if prior in (None, 0):
        return gate.receipt(frame, prior, sigma)
    if type(prior) is int and prior in (3, 5, 7) and sigma == 0:
        try:
            if evaluate(frame.rgb, frame.depth, frame.far, prior+2)['candidate']:
                return ('TARGET' if prior == 7 else 'BELOW', prior+2)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            pass
    return gate.REFUSED


def fresh(frame, fk, prefix):
    g, route, R, t, tip, axis, _, jaw, hinge = align.observe(frame, fk, prefix)
    f = float(frame['focal'])
    solution, _, _ = live.reader._solve_work(frame['rgb'], frame['depth'], focal=f, far=float(frame['far']),
                                            sigma=0., prefix_mm=prefix, goal_mm=9)
    target = prefix+2
    check(solution is not None and target in solution[3], 'missing protected station')
    rotation = np.column_stack((hinge, np.cross(jaw, hinge), jaw))
    blade = align.unit(-rotation@fk.blade_local()[0][0])
    room = min(float((R@p+t-tip)@axis)-optics.optics.pixel_reserve(replace(g, limit=p), f)
               for p in solution[3][target])
    return dict(target=target, room_mm=(room-align.bound(fk, rotation, axis)-.0003)*1000-align.camera.LIMIT,
                blade_deg=float(np.rad2deg(np.arccos(np.clip(blade@axis, -1., 1.)))), route=route)


class World(preview.World):
    def propose(self, frame, limits, prefix, amount):
        return align.plan(frame, self.model, limits, prefix, amount, 4.5, .3)

    def corrected(self):
        return self.io.closures == 1

    def solve(self, p, axis, opening):
        q = super().solve(p, axis, opening)
        data = self.io.report
        if (not self.corrected() or not data['clearances'] or data['clearances'][-1]['tick'] != self.tick):
            return q
        phase = self.io.optics.phase
        meta = data['captures'][phase]
        check(self.io.closed() and meta['closed'] and meta['tick'] == self.tick, 'unexpected planning frame')
        with align.camera.file_for(self.io.optics.a.out, phase, meta) as frame:
            check(np.array_equal(frame['q'], self.q()), 'stale plan')
            amount = float(np.linalg.norm(p-self.model.pose(self.q())[:, 3]))
            goal, info = self.propose(frame, np.asarray(self.io.limits()), meta['work_prefix'], amount)
        data.setdefault('advances', {})[phase] = info
        return goal

    def open_guard(self, frame, prefix):
        return fresh(frame, self.model, prefix)

    def sweep_room(self, p):
        room = super().sweep_room(p)
        if self.corrected() and not self.io.closed():
            data, phase = self.io.report, self.io.optics.phase
            meta = data['captures'][phase]
            with align.camera.file_for(self.io.optics.a.out, phase, meta) as frame:
                check(np.array_equal(frame['q'], self.q()), 'stale open observation')
                guard = self.open_guard(frame, meta['work_prefix'])
            data.setdefault('open_guards', {})[phase] = guard
            check(guard['room_mm'] >= 0 and guard['blade_deg'] <= 5., 'protected station or blade veto')
        return room


class Port(preview.Port):
    def cut(self):
        if not self.closures:
            return super().cut()
        check(self.closures == 1, STOP)
        batch = base.load(self.w.args.out.parent/'registration.json')
        check(self.safe() and not self.closed() and self.optics.phase in self.report['open_guards']
              and np.allclose(self.report['moves'][-1]['q'], batch['second_targets'][self.report['slot']],
                              atol=1e-9, rtol=0), 'different second plan')
        return preview.BasePort.cut(self)

    def log_receipt(self, prior, val, n):
        if self.closures < 2:
            return super().log_receipt(prior, val, n)
        preview.BasePort.log_receipt(self, prior, val, n)
        check(self.closures == 2 and not self.alt and self.stationary() and (prior, val, n) == (3, 'BELOW', 5),
              'second optical review refused')


def worker(port, jobs):
    batch, refs = registration()
    check(optics.digest(batch) == base.sha256(jobs[0][0].out.parent/'registration.json'), 'registration drift')
    with preview.install(batch, refs, Port, World, receipt):
        return live.third.worker(port, jobs)


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration()[0], worker)
