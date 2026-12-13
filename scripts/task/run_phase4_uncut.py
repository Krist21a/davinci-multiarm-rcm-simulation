"""Phase 4 mechanical screen only. No cutter actuation or visual decisions."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_specimen as plain
import run_phase3_bilateral_vision as joint
import run_phase3_closed_loop as previous
from phase4_specimen import ROOT, base, check, cut

SPEC = ROOT/'config/task/phase4_uncut_v1.json'
PRIOR = ROOT/'validation/task/phase3_closed_loop_v1/summary.json'
PARENT = ROOT/'config/task/phase3_closed_loop_v1.json'
pilot = joint.pilot


def registration():
    spec, ref = base.load(SPEC), base.load(PRIOR)
    batch, _ = previous.registration(PARENT)
    slots = {c['name']: c['run_sha256'] for c in ref['cases'] if c['confirmed'] and c['mode'] == 'fixed'}
    check(base.sha256(PRIOR) == spec['prior_sha256'] and ref['passed']
          and list(slots) == list(spec['waypoints']) == list(batch['cases'])
          and all(v['indices'] == [0, 13, 14, 15] and v['run_sha256'] == slots[k]
                  for k, v in spec['waypoints'].items())
          and spec['specimens'] == list(plain.SPECIMENS) and spec['offsets_mm'] == [0, -2]
          and spec['mode'] == 'fixed' and spec['band_m'] == .0001, 'unregistered screen')
    files = [SPEC, PRIOR, PARENT, Path(__file__), Path(plain.__file__), Path(joint.__file__),
             Path(cut.__file__), plain.BEND, plain.SURFACE, cut.RIM, cut.grip.CONTACT,
             plain.TISSUE/'tissue.lua', ROOT/'scripts/task/seam_damage_v2.py',
             ROOT/'scripts/task/seam_topology.py', ROOT/'scripts/analysis/verify_phase3_bilateral_vision.py']
    batch.update(stage=spec['id'], mode='fixed', mechanical=spec,
                 mechanical_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files})
    return batch


class UncutWorld(plain.PlainWorld):
    def call(self, name, *args):
        if name == 'setGrip' and args[0] == self.index[self.cutter]:
            raise ValueError('no scissor commands allowed')
        return super().call(name, *args)


def poses(trial, inputs, offset):
    w, p = trial.w, trial.port
    out = []
    for seed in inputs:
        q = np.asarray(seed)
        m = w.args.model.pose(q)
        point = m[:, 3]+offset*.001*trial.normal
        solution = cut.grip.tool_pose.solve(w.args.model.pose, q, p.limits(), point, m[:, 2],
                                            m[:, 0], yaw_col=0, tol_p=1e-6, tol_axis=.0001)
        target = solution['q']
        fk = w.args.model.pose(target)
        error = float(np.linalg.norm(fk[:, 3]-point))
        lo, hi = p.limits()
        check(solution['converged'] and error <= 1e-6 and np.max(np.abs(target[:2])) <= 3
              and np.all((lo <= target) & (target <= hi))
              and np.max(np.abs(fk[:, :3]-m[:, :3])) <= .0002, 'IK check failed')
        out.append(dict(q=target.tolist(), error_m=error))
    return out


class DryTrial(joint.JointTrial):
    def handoff(self, data):
        w, p, r = self.w, self.port, self.r
        nodes, tcp = zip(*self.raw)
        pin = joint.digest(nodes, tcp, w.u, w.v, 128)
        r.update(preload_sha256=pin, plain=w.audit_plain())
        check(len(self.raw) == 128 and pin == r['expected_preload'] and p.ready() and p.safe(),
              'changed preload or pose')
        spec = base.load(SPEC)
        q = spec['waypoints'][w.args.challenge]['q']
        data.update(closures=0, nominal=poses(self, q, 0), clearance=poses(self, q, -2))
        path = [data['nominal'][0]['q']]+[m['q'] for m in data['clearance']]
        w.on_step = self.watch
        try:
            for index, target in enumerate(path+path[-2::-1]+[p.ready_q]):
                self.phase('dry_'+str(index))
                cut.Trial.move(self, np.asarray(target))
                if index in (0, 4):
                    self.sample('hold_'+str(index), True, 0)
            check(p.ready() and p.safe() and not p.closures, 'closed return failed')
            self.final = self.sample('ready', True, 0)
            data.update(ready=True, closed=True, moves=r['moves'])
        finally:
            w.on_step = None
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k, f in enumerate((None, .75, .5, .25, 0.)):
            if f is not None:
                self.edges_pose(f)
            if f == 0.:
                w.steps(10)
            edges = self.sample('release_'+str(k), False, 0)
            check(p.ready() and np.array_equal(edges, self.initial), 'damage on release')
        self.phase('complete')


def worker(port, jobs):
    for a, plan, cfg, r in jobs:
        path = a.out.parent/'registration.json'
        batch = base.load(path)
        check(base.sha256(path) == r['batch_sha256'] and batch['mechanical'] == base.load(SPEC)
              and batch['specimen'] == a.out.parent.name, 'changed job')
        for f, pin in batch['mechanical_sources'].items():
            check(base.sha256(ROOT/f) == pin, 'source drift '+f)
        a.specimen, a.band = batch['specimen'], batch['mechanical']['band_m']
        plain.configure(cfg)
    with patch.object(joint, 'JointWorld', UncutWorld), patch.object(joint, 'JointTrial', DryTrial):
        return joint.worker(port, jobs)


def launch(args, batch, specimen):
    pilot.collect(args, dict(batch, specimen=specimen), worker)


def main():
    args = pilot.parser().parse_args()
    check(args.port == 24780 and args.workers == 4, 'four dedicated local workers')
    batch = registration()
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    with ProcessPoolExecutor(2) as pool:
        futures = []
        for i, specimen in enumerate(plain.SPECIMENS):
            a = copy(args)
            a.out, a.port, a.workers = args.out/specimen, args.port+2*i, 2
            futures.append(pool.submit(launch, a, batch, specimen))
        for f in futures:
            f.result()


if __name__ == '__main__':
    main()
