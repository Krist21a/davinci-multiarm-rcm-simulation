"""Fresh, registered marked-hinge work-camera trials. No writes to historical batches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/f) for f in ('task', 'vision', 'analysis', 'build', 'learn')]
import marked_hinge_sim_lane as lane
import phase2_work as optics
import run_m5_v4_hinge_closed_loop_v3 as parent
from run_m5_v4_hinge_closed_loop_v3 import base, check, load, verify, write

SPEC = ROOT/'config/task/phase2_optics_v1.json'
MILESTONE = ROOT/'validation/task/bilateral_demo_v2/summary.json'
SCORER = ROOT/'scripts/analysis/verify_phase2_optics.py'
RESULT = ROOT/'validation/task/phase2_optics_v1/summary.json'


def digest(value):
    return sha256((json.dumps(value, indent=2, allow_nan=False)+'\n').encode()).hexdigest()


def registration(spec=SPEC):
    plan = load(spec)
    verify(parent.OUT/'registration.json', plan['parent_sha256'])
    parent.lock()
    proof = load(verify(MILESTONE, plan['milestone_sha256']))
    check(proof['milestone_verified'] and len(proof['reproduced']) == 8, 'missing mechanical milestone')
    files = [spec, Path(__file__), Path(lane.__file__), Path(optics.__file__), SCORER]
    if plan['mode'] == 'observe':
        check(spec == SPEC and len(plan['cases']) == 6 and
              {(c['first_mm'], c['work_yaw_deg']) for c in plan['cases'].values()} ==
              {(b, y) for b in (2, 3) for y in (2.9, 3., 3.1)}, 'incomplete development grid')
    else:
        check(plan['mode'] == 'control' and spec.parent == SPEC.parent, 'invalid visual protocol')
        check((plan['phase'], plan['previous']) in (('2.17', 'phase2_optics_v1'),
                                                     ('2.18', 'phase2_visual_control_v1')),
              'unexpected predecessor')
        prior = ROOT/'validation/task'/plan['previous']/'summary.json'
        ref = load(verify(prior, plan['previous_sha256']))
        check(ref['id'] == plan['previous'] and ref['qualified'], 'previous optical evidence missing')
        for file in (Path(__file__), Path(optics.__file__), SCORER):
            check(ref['sources'][file.name] == base.sha256(file), 'controller or scorer changed after screen')
        original = load(SPEC)['cases']
        if plan['phase'] == '2.17':
            check(plan['cases'] == original, 'different paired inputs')
        else:
            old_views = {c['work_yaw_deg'] for c in original.values()}
            views = {c['work_yaw_deg'] for c in plan['cases'].values()}
            check(len(views) >= 2 and not views & old_views and len(plan['cases']) == 2*len(views)
                  and all({c['first_mm'] for c in plan['cases'].values() if c['work_yaw_deg'] == yaw}
                          == {2, 3} for yaw in views), 'holdout overlaps development or is incomplete')
    for item in plan['cases'].values():
        check(2 <= item['first_mm'] <= 3 and 2.5 <= item['work_yaw_deg'] <= 3.5, 'outside study inputs')
    return dict(plan=plan, sources={p.name: base.sha256(p) for p in files})


class World(parent.World):
    def work(self, closed, prefix_mm):
        f = self.capture(False, closed)
        io = self.io
        io.work_prefix(prefix_mm)
        g, route = parent.observe(f.rgb, f.depth, f.focal, f.far, self.sigma, prefix_mm)
        rec = io.report['captures'][io.optics.phase]
        rec['chart_route'] = route
        if g is None or f.tip is None:
            io.work_estimate(None)
            self.work_refusal = 'missing chart or optical marker at tick '+str(f.tick)
            return None
        revised, delta = optics.candidate(g, f.focal)
        update = io.report['mode'] == 'control' and prefix_mm >= 6
        rec.update(pixel_m=delta, applied=update)
        p = parent.work_pose(f, revised if update else g, self.epoch)
        io.work_estimate((p.chart.direction, p.chart.limit-p.tip))
        return p

    def sweep_room(self, p):
        space = super().sweep_room(p)
        cap = self.io.report['input']['first_mm']
        # The original FSM still subtracts its 0.15 mm planning reserve and
        # requires a fresh optical pose and sweep check before every closure.
        closed = self.io.closed()
        if closed and 'tool_limits' not in self.io.report:
            self.io.report['tool_limits'] = [a.tolist() for a in self.io.limits()]
        allowed = min(space, .001*cap+.00015) if closed and p.chart.prefix_mm == 0 else space
        self.io.report['clearances'].append(dict(tick=p.tick, closed=closed, room_m=space, allowed_m=allowed))
        return allowed


def episode(args, plan, name, pin):
    slot = plan['cases'][name]
    a = copy(args)
    a.case, a.variant, a.out = 'nominal', 'transverse_hinge_v1', args.out/name
    a.out.mkdir(exist_ok=False)
    (a.out/'scoring').mkdir()
    cfg, task, saved, _ = base.prepare(a)
    cfg = deepcopy(cfg)
    cfg['views']['ecm_work'][0] = slot['work_yaw_deg']
    report = dict(case='nominal', slot=name, input=slot, mode=plan['mode'], registration_sha256=pin,
                  trace=[], moves=[], captures={}, receipts={}, scoring_sidecars={}, review_sidecars={},
                  clearances=[], event={}, error=None)
    print('Starting', name, slot, flush=True)
    try:
        with TemporaryDirectory(dir=a.stage_dir, prefix='p2opt_') as tmp:
            a.stage_dir = Path(tmp)
            with lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as instance:
                report['dedicated'] = instance
                client, sim = base.connect(a)
                try:
                    w = parent.term.Acquisition(client, sim, a, task, mode='full')
                    w.truth.strict = True
                    # Each subprocess owns one episode at a time. Keep the original
                    # staged scene, review reader, safety interlocks and FSM intact.
                    original = parent.World
                    try:
                        parent.World = World
                        parent.episode(w, a, cfg, saved, report)
                    finally:
                        parent.World = original
                finally:
                    base.stop_simulation(client, sim)
    except Exception as exc:
        report['error'] = type(exc).__name__+' '+str(exc)
        raise
    finally:
        write(a.out/'run.json', report)
        print('Finished', name, report.get('state'), report.get('reason'), report['error'], flush=True)
    return base.sha256(a.out/'run.json')


def worker(args, port, names, plan, pin):
    args.port = port
    return {n: episode(args, plan, n, pin) for n in names}


def collect(a):
    reg = registration(a.spec.resolve())
    ports = range(a.port, a.port+a.workers)
    check(a.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local only')
    check(a.launch_simulator.is_file() and str(a.stage_dir.resolve()).isascii(), 'check simulator and staging')
    check(not any(lane.listening(p+k) for p in ports for k in (0, 20)), 'reserved port occupied')
    a.stage_dir.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out/'registration.json', reg)
    pin = base.sha256(a.out/'registration.json')
    names = list(reg['plan']['cases'])
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(worker, a, p, names[i::a.workers], reg['plan'], pin) for i, p in enumerate(ports)]
        results = {n: h for job in jobs for n, h in job.result().items()}
    write(a.out/'outcomes.json', {n: results[n] for n in names})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24780)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spec', type=Path, default=SPEC)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    collect(parser.parse_args())
