"""Phase 2.5. Run one fresh, pre-registered grid of guarded PBD trials."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
import traceback

import run_bilateral_regrasp_v1 as live

ROOT, base, check = live.ROOT, live.base, live.check
SPEC = ROOT/'config/task/bilateral_robustness_v1.json'
PARENT = ROOT/'validation/task/bilateral_regrasp_v1/summary.json'


def settings(spec, name):
    """Material and pose overrides only. Never derive a threshold from a case."""
    case = spec['cases'][name]
    grip, recovery = base.load(live.grip.SPEC), base.load(live.SPEC)
    allowed = {'friction', 'layer_m', 'depth_mm', 'review', 'offset_v_mm'}
    changes = set(case)-{'fault'}
    check(len(changes) <= 1 and changes <= allowed, 'invalid factor set')
    kind = case['fault']
    check((kind == 'drop' and 'offset_v_mm' not in case)
          or (kind == 'slip' and changes == {'offset_v_mm'} and abs(case['offset_v_mm']) == .4)
          or (kind == 'nominal' and not changes and name == 'nominal'), 'invalid challenge')
    for k in ('friction', 'layer_m'):
        if k in case:
            grip[k] = case[k]
    if 'depth_mm' in case:
        grip['arms']['psm1']['depth_mm'] = case['depth_mm']
    challenge = recovery['scenarios'][kind]
    if kind == 'slip':
        challenge['offset_v_mm'] = case['offset_v_mm']
    review = case.get('review', 2)
    step = spec['review_end_steps'][str(review)]
    check(review in (1, 2, 3) and step == 143+71*review, 'not a closed review end')
    recovery.update(injection_after_step=step, scenarios={name: challenge})
    return grip, recovery


def manifest():
    parent = base.load(PARENT)
    check(parent['verified'], 'missing prior evidence')
    return dict(screen=base.load(SPEC), spec_sha256=base.sha256(SPEC),
                runner_sha256=base.sha256(Path(__file__)), parent_sha256=base.sha256(PARENT),
                sources=parent['sources'])


def prepare(args, name, batch):
    a = copy(args)
    a.out, a.challenge = args.out/name, name
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    r = live.registration(a, saved)
    check(r['hashes'] == batch['sources'], 'changed Phase 2.4 code or inputs')
    r['grip'], r['recovery'] = settings(batch['screen'], name)
    r.update(batch_sha256=base.sha256(args.out/'registration.json'), slot=batch['screen']['cases'][name],
             outcome='pending')
    a.out.mkdir(exist_ok=False)
    base.write(a.out/'protocol.json', r)
    return a, plan, cfg, r


def simulate(a, plan, cfg, report):
    with TemporaryDirectory(dir=a.stage_dir, prefix='bilateral_') as temporary:
        a.stage_dir = Path(temporary)
        with live.grip.lane.dedicated(a.launch_simulator, a.port, a.out/'simulator.log') as instance:
            report['dedicated'] = instance
            client, sim = base.connect(a)
            try:
                w = live.cut.CutWorld(client, sim, a, cfg, mode='full')
                w.truth.strict = True
                report['controller_sha256'] = w.controller_sha256
                check(w.controller_sha256 == base.load(live.tension.PARENT)['controller_sha256'],
                      'different staged physics')
                try:
                    live.run_trial(w, plan, report)
                except ValueError as exc:
                    # Mechanical refusals keep their complete partial evidence.
                    report.update(outcome='rejected', error=str(exc), traceback=traceback.format_exc())
                else:
                    check(report['phase'] == 'complete', 'incomplete trajectory')
                    report.update(outcome='completed', passed=True)
            finally:
                base.stop_simulation(client, sim)


def worker(port, pending):
    results = {}
    while True:
        try:
            a, plan, cfg, r = pending.get_nowait()
        except Empty:
            return results
        a.port = port
        print('Starting', a.challenge, 'port', port, flush=True)
        try:
            simulate(a, plan, cfg, r)
        except Exception as exc:
            r.update(outcome='infrastructure_error', passed=False, error=str(exc), traceback=traceback.format_exc())
        finally:
            base.write(a.out/'result.json', r)
        results[a.challenge] = r['outcome']
        print('Finished', a.challenge, r['outcome'], r.get('error', ''), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24780)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--launch-simulator', type=Path, default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    ports = range(args.port, args.port+args.workers)
    check(args.host in ('127.0.0.1', 'localhost') and set(ports) <= set(range(24780, 24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging path')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0, 20)), 'port occupied')
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    batch = manifest()
    args.out.mkdir(parents=True, exist_ok=False)
    base.write(args.out/'registration.json', batch)
    pending = Queue()
    for name in batch['screen']['cases']:
        pending.put(prepare(args, name, batch))
    # A single worker owns each pair of ports. No shared client or scene file.
    with ThreadPoolExecutor(args.workers) as pool:
        workers = [pool.submit(worker, port, pending) for port in ports]
        outcomes = {k: v for f in workers for k, v in f.result().items()}
    base.write(args.out/'outcomes.json', outcomes)
    check(outcomes.keys() == batch['screen']['cases'].keys() and 'infrastructure_error' not in outcomes.values(),
          'incomplete screen, inspect results')
    print('Collection finished. Run verify_bilateral_robustness_v1.py for scoring.')


if __name__ == '__main__':
    main()
