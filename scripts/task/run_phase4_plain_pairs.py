"""P1 only. Collect opposite native endpoints on the unprinted stock coupon."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_sensor as sensor
import run_phase4_uncut as screen
from run_phase4_uncut import ROOT, base, check, cut, joint, pilot, plain

SPEC = ROOT/'config/task/phase4_plain_pairs_v1.json'
GATE = ROOT/'validation/task/phase4_uncut_v1/summary.json'


def registration():
    spec, result = base.load(SPEC), base.load(GATE)
    batch = screen.registration()
    check(base.sha256(GATE) == spec['uncut_sha256'] and result['passed']
          and result['sources'] == batch['mechanical_sources']
          and len(spec['bands_m']) == 4 and set(spec['bands_m']) == set(plain.BANDS)
          and spec['offset_before_diagonal_mm'] == [.5, .36] and spec['sigma_m'] == .0005,
          'invalid P1 protocol or mechanical screen')
    name = spec['source']
    jobs = {}
    for i, band in enumerate(spec['bands_m']):
        for j in range(2):
            key = f'probe_{i}_{j}'
            jobs[key] = dict(band=band, offset_mm=spec['offset_before_diagonal_mm'][(i+j)%2],
                             seed=spec['seed_base']+i*2+j)
    for k in ('cases', 'placements', 'offsets'):
        batch[k] = {n:batch[k][name] for n in jobs}
    batch['joint']['preload_sha256'] = {n:batch['joint']['preload_sha256'][name]
                                       if job['band'] == .0001 else None for n, job in jobs.items()}
    files = [SPEC, GATE, Path(__file__), Path(sensor.__file__)]
    batch.update(stage=spec['id'], acquisition=spec, probes=jobs,
                 acquisition_sources={p.relative_to(ROOT).as_posix():base.sha256(p) for p in files})
    return batch


class PairTrial(joint.JointTrial):
    def handoff(self, data):
        w, p, r = self.w, self.port, self.r
        nodes, tcp = zip(*self.raw)
        pin = joint.digest(nodes, tcp, w.u, w.v, 128)
        r.update(preload_sha256=pin, plain=w.audit_plain())
        check(len(self.raw) == 128 and (not r['expected_preload'] or pin == r['expected_preload'])
              and p.ready() and p.safe() and r['plain']['skins'] == [1196, 144], 'unqualified preload')
        rng, spec = np.random.default_rng(w.args.probe['seed']), base.load(SPEC)
        data.update(mode='mechanical_acquisition', closures=0, authorized=False, q_before_closure=[])
        w.on_step = self.watch
        try:
            self.phase('reference')
            with w.truth.purpose('mechanical_cut_planning'):
                sheet = w.nodes()
            _, z, x = cut.aim(sheet, 3, w.args.model, w.u, w.v, .1)
            self.entry = self.solve(sheet[0, 11:13].mean(0)-.005*w.v, z, x)
            cut.Trial.move(self, self.entry)
            sensor.capture(self, data, 'work', rng, spec)
            p._fixed_view('review')
            sensor.capture(self, data, 'review', rng, spec)
            for k, target in enumerate(self.spec['targets']):
                self.phase('approach')
                p._fixed_view('work')
                offset = w.args.probe['offset_mm'] if k == 3 else self.spec['aim_before_diagonal_mm']
                with w.truth.purpose('mechanical_cut_planning'):
                    sheet = w.nodes()
                aim, z, x = cut.aim(sheet, target, w.args.model, w.u, w.v, offset)
                start = self.solve(aim-.001*self.spec['max_advance_mm'][k]*w.v, z, x)
                cut.Trial.move(self, start)
                end = self.solve(aim, z, x)
                self.scissors(True)
                cut.Trial.move(self, end, closed=False)
                with w.truth.purpose('mechanical_cut_planning'):
                    fresh = w.nodes()
                current, _, _ = cut.aim(fresh, target, w.args.model, w.u, w.v, offset)
                check(np.linalg.norm(aim-current) < .00005, 'stale mechanical target')
                r['room_mm'].append(cut.check_sweep(w, fresh, target, aim))
                sensor.capture(self, data, 'work', rng, spec)
                data['q_before_closure'].append(p.q().tolist())
                self.scissors(False)
                data['closures'] = p.closures
                cut.Trial.move(self, start)
                cut.Trial.move(self, self.entry)
                self.phase('review_'+str(target))
                self.parked()
                p._fixed_view('review')
                w.steps(5)
                check(self.tick == 30, 'incomplete review window')
                self.sample('hold_'+str(k+1), True, target if k < 3 else None)
                sensor.capture(self, data, 'review', rng, spec)
            check(p.closures == 4 and p.safe() and p.closed() and len(data['captures']) == 10,
                  'incomplete acquisition')
            data.update(closed=True, state='HELD_FOR_SCORING')
            self.phase('complete')
        finally:
            w.on_step = None


def worker(port, jobs):
    for a, _, cfg, r in jobs:
        path = a.out.parent/'registration.json'
        batch = base.load(path)
        check(base.sha256(path) == r['batch_sha256'] and batch['acquisition'] == base.load(SPEC),
              'job changed')
        for path, pin in {**batch['mechanical_sources'], **batch['acquisition_sources']}.items():
            check(base.sha256(ROOT/path) == pin, 'source drift '+path)
        a.probe = batch['probes'][a.challenge]
        a.specimen, a.band = 'stock', a.probe['band']
        plain.configure(cfg)
    with patch.object(joint, 'JointWorld', plain.PlainWorld), patch.object(joint, 'JointTrial', PairTrial):
        return joint.worker(port, jobs)


if __name__ == '__main__':
    args = pilot.parser().parse_args()
    pilot.collect(args, registration(), worker)
