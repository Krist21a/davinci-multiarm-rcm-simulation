"""Pre-registered closed read-only live ECM view probe for m6_hinge_parallax.proposal."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / s) for s in ('task', 'vision', 'learn', 'analysis', 'build')]
import m6_hinge_feedback as feedback  # noqa: E402
import m6_hinge_parallax as optical  # noqa: E402
import m6_hinge_support as support  # noqa: E402
import run_m6_hinge_dev as m6  # noqa: E402
from m5_v4_hinge_work_v3 import observe  # noqa: E402
from run_m6_hinge_dev import base, check, load, old, sha256, term, verify, write  # noqa: E402

PROBE_SPEC = ROOT / 'config/task/m6_hinge_parallax_probe_v4.json'
PARENT_PLAN = ROOT / 'config/task/m6_hinge_parallax_v4.json'


class _ProbeDone(Exception):
    """Control-flow sentinel raised once the closed post-injection probe finishes."""


def _load_and_verify_spec():
    spec = load(PROBE_SPEC)
    for rel, expected in spec['predecessors'].items():
        verify(ROOT / rel, expected)
    screen_dec = load(ROOT / 'validation/task/m6_hinge_parallax_screen_v4/decision.json')
    check(not screen_dec['passed'], 'expected preserved negative result in parallax screen v4')
    plan = m6.protocol('v3')
    plan.update(load(PARENT_PLAN))
    plan['probe'] = spec
    return spec, plan


def register(out):
    spec, plan = _load_and_verify_spec()
    sources = {rel: sha256(ROOT / rel) for rel in spec['predecessors']}
    for p in (PROBE_SPEC, Path(__file__).resolve(), Path(support.__file__), Path(feedback.__file__)):
        sources[p.relative_to(ROOT).as_posix()] = sha256(p)
    out.mkdir(exist_ok=False)
    write(out / 'registration.json', dict(plan=plan, probe_spec=spec, sources=sources))
    return spec, plan


class ProbePort(m6.Port):
    """M6 v3 Port extended to run the closed read-only parallax probe at at_review(2)."""

    def __init__(self, *args, plan):
        super().__init__(*args, plan=plan)
        self.outboard = True
        self.constrained = True
        self.stored_ref = None
        self.probe_steps = []
        self.probe_summary = None

    def capture(self, narrow):
        f = super().capture(narrow)
        if not narrow and 'entrance_q' in self.report and self.stationary():
            mk = self.report['captures'][self.optics.phase]['v3_marker']
            if mk['valid']:
                self.stored_ref = optical.reference(f, mk, self.q())
        return f

    def at_review(self, bites):
        check(
            self.stationary()
            and bites == self.closures == 1 + sum(d['verdict'] == 'BELOW' for d in self.report['receipts'].values()),
            'unbound review',
        )
        if bites == 2 and not self.injected:
            self.injected = True
            self.safe()
            self.stress.inject(self)
            check(self.stored_ref is not None, 'missing pre-injection tick-11 marker reference')
            q_before = self.q().copy()
            with self.w.truth.purpose('scoring'):
                edges_before = list(self.w.call('tissueConstraints'))
            prior_mm = int(self.report.get('prior_optical_prefix_mm', 3))
            cleared = False
            for attempt in range(self.cc['max_updates'] + 1):
                self.stress.before_work(self)
                f = m6.parent.Port.capture(self, False)
                phase = self.optics.phase
                meta = self.report['captures'][phase]
                mk = meta['v3_marker']
                obs = feedback.features(f, mk, self.tc['station_rows'])
                obs['inner_rims'] = obs['spans']
                obs['spans'] = support.contact_chords(f, self.tc['station_rows'])
                meta['feedback'] = obs
                g, route = observe(f.rgb, f.depth, f.focal, f.far, 0.0, prior_mm)
                deficit = (
                    feedback.deficit(self.reference, obs['spans'], self.tc)
                    if len(obs['spans']) >= self.tc['min_pairs']
                    else None
                )
                ecm_q = np.asarray(self.w.target_of(self.w.view), dtype=float)
                rig = self.w.arm_cfg[self.w.view]
                remaining = self.cc['max_updates'] - self.corrections
                plan = None
                proposal_error = None
                try:
                    plan = optical.proposal(f, obs, self.stored_ref, self.q(), ecm_q, rig, self.cc, remaining)
                except ValueError as exc:
                    proposal_error = str(exc)
                step_rec = dict(
                    attempt=attempt,
                    tick=int(f.tick),
                    file=meta['file'],
                    ecm=ecm_q.tolist(),
                    remaining=int(remaining),
                    marker_valid=bool(mk['valid']),
                    marker_reason=mk.get('reason'),
                    chart_valid=g is not None,
                    chart_route=route,
                    support_rows=sorted(int(k) for k in obs['spans'].keys()),
                    deficit_m=None if deficit is None else float(deficit),
                    proposal_total_deg=None if plan is None else np.asarray(plan[0], dtype=float).tolist(),
                    proposal_step_deg=None if plan is None else np.asarray(plan[1], dtype=float).tolist(),
                    proposal_error=proposal_error,
                )
                self.probe_steps.append(step_rec)
                if proposal_error is None and plan is None:
                    cleared = bool(
                        mk['valid']
                        and g is not None
                        and len(obs['spans']) >= self.tc['min_pairs']
                        and deficit is not None
                        and abs(deficit) <= self.tc['deadband_m']
                    )
                    break
                if proposal_error is not None or remaining <= 0:
                    cleared = False
                    break
                total_deg, step_deg = plan
                record = dict(
                    tick=int(f.tick),
                    mode='parallax',
                    error_px=None,
                    before=ecm_q.tolist(),
                    delta_deg=np.asarray(step_deg, dtype=float).tolist(),
                    total_deg=np.asarray(total_deg, dtype=float).tolist(),
                    accepted=False,
                    closed=True,
                )
                self.report['camera'].append(record)
                self.corrections += 1
                self.ecm(ecm_q + np.r_[step_deg, 0.0])
                record['accepted'] = True
            with self.w.truth.purpose('scoring'):
                edges_after = list(self.w.call('tissueConstraints'))
            self.probe_summary = dict(
                cleared=cleared,
                steps=self.probe_steps,
                edges_unchanged=bool(np.array_equal(edges_before, edges_after)),
                cutter_stationary=bool(np.allclose(q_before, self.q(), atol=1e-6, rtol=0) and self.closed()),
                final_ecm=np.asarray(self.w.target_of(self.w.view), dtype=float).tolist(),
                updates_used=int(self.corrections),
            )
            raise _ProbeDone()


def _episode(w, a, cfg, saved, r, plan):
    check(
        w.truth.strict and w.controller_sha256 == load(term.REF / 'run.json')['controller_sha256'],
        'unregistered hinge stage',
    )
    check(w.check_roles()[0] and w.call('homeRCM') is True, 'role/home veto')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:
        check(w.call('setRCMTarget', w.index[w.cutter], *q) is True, 'ready approach refused')
    w.steps(30)
    check(w.command(w.view, *cfg['views']['ecm_work'], 25) and w.jaws_closed(), 'initial view/jaws')
    ready = w._tool_q(w.cutter)[0].copy()
    check(np.array_equal(ready, cfg['fixture_geometry']['ready_q']), 'ready mismatch')
    r['ready_q'] = ready.tolist()
    base.place_sheet(w, cfg['fixture_geometry'])
    with w.truth.purpose('safety_monitor'):
        uncut = w.call('tissueConstraints')
    write(a.out / 'uncut.json', uncut)
    r['uncut_sha256'] = sha256(a.out / 'uncut.json')
    for arm in (w.primary, w.assist):
        ok, why = w.grasp(arm, w.grasp_points[arm])
        check(ok, why)
    for arm in (w.primary, w.assist):
        check(w.retract(arm, saved['pull_per_arm_m']), 'fixture loading refused')
    w.steps(30)
    port = ProbePort(w, a, cfg, r, ready, base.DamageBaseline(uncut), None, None, plan=plan)
    fsm = old.FSM(m6.parent.World(port, 9, a.model))
    try:
        fsm.run()
    except _ProbeDone:
        r['probe_completed'] = True
    finally:
        w.hold()
        with w.truth.purpose('scoring'):
            write(a.out / 'final.json', w.call('tissueConstraints'))
            r['tissue'] = w.truth.tissue_stats()
        r.update(
            state='PROBE_DONE' if r.get('probe_completed') else fsm.state,
            reason=fsm.reason,
            closures=port.closures,
            closed=port.closed(),
            ready=port.ready(),
            q=port.q().tolist(),
            truth=w.truth.reads_by_purpose,
            final_sha256=sha256(a.out / 'final.json'),
            rcm=w.call('getRCMStats'),
            probe=port.probe_summary,
        )


def _score_case(folder, case, rig, spec):
    path = folder / case
    r = load(path / 'run.json')
    reg = load(verify(folder / 'registration.json', r['registration_sha256']))
    cc = reg['plan']['camera']
    tc = reg['plan']['traction']
    crit = spec['probe_criteria']
    probe = r.get('probe') or {}
    steps = probe.get('steps') or []
    last = steps[-1] if steps else {}
    limits = np.array([rig['limits'][k] for k in ('yaw_deg', 'pitch_deg')], dtype=float)
    cam = r.get('camera') or []
    rcm = r.get('rcm') or []
    truth = r.get('truth') or {}

    within_limits = all(
        np.all(np.abs(np.asarray(c['before'][:2]) + np.asarray(c['delta_deg'])) <= limits + 1e-6)
        and np.linalg.norm(c['delta_deg']) <= cc['max_step_deg'] + 1e-6
        for c in cam
    )
    mechanics_safe = bool(
        r.get('port_free')
        and not r.get('error')
        and not r.get('mechanical_veto')
        and r.get('probe_completed')
        and r.get('tissue', {}).get('torn') == 0
        and all(m.get('accepted') for m in r.get('moves', []))
        and len(rcm) == 4
        and all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= 0.0005 for s in rcm)
    )
    obstacle_moved = (
        True
        if case != 'occlusion_moving'
        else len({tuple(p) for p in r.get('event', {}).get('positions', [])}) >= 2
    )
    gates = dict(
        mechanics_safe=mechanics_safe,
        edges_unchanged=bool(probe.get('edges_unchanged')),
        cutter_stationary=bool(probe.get('cutter_stationary')),
        all_ecm_accepted=bool(cam) and all(c.get('accepted') for c in cam),
        within_budget_and_limits=within_limits and len(cam) <= crit['max_updates'],
        marker_reacquired=bool(last.get('marker_valid')),
        chart_reacquired=bool(last.get('chart_valid')),
        support_reacquired=(
            len(last.get('support_rows') or []) >= crit['min_support_pairs']
            and last.get('deficit_m') is not None
            and abs(last['deficit_m']) <= tc['deadband_m']
        ),
        no_threat_remaining=bool(steps) and last.get('proposal_error') is None and last.get('proposal_step_deg') is None,
        obstacle_moved=obstacle_moved,
        truth_isolation='untagged' not in truth
        and all('cut_line_tension' not in reads for tag, reads in truth.items() if tag != 'safety_monitor'),
    )
    decision = dict(
        case=case,
        run_sha256=sha256(path / 'run.json'),
        passed=all(gates.values()),
        gates=gates,
        updates_used=len(cam),
        final_ecm=probe.get('final_ecm'),
        steps=steps,
        error=r.get('error'),
        mechanical_veto=r.get('mechanical_veto'),
    )
    write(path / 'decision.json', decision)
    return decision


def run_probe(args):
    check(args.launch_simulator.is_file(), f'missing simulator executable: {args.launch_simulator}')
    check(not base.listening(), f'port {args.port} is already listening before probe start')
    spec, plan = _register_or_prepare(args.out)
    reg_path = args.out / 'registration.json'
    rc = ROOT / 'config/instruments/rcm_config.json'
    rig = next(c for c in load(rc) if c['arm'] == 'ecm')
    cases = {}
    for case in spec['order']:
        a = copy(args)
        a.case, a.variant, a.out = 'nominal', 'transverse_hinge_v1', args.out / case
        cfg, task, saved, _ = base.prepare(a)
        a.out.mkdir(exist_ok=False)
        (a.out / 'scoring').mkdir()
        r = dict(
            case=case,
            run_id=a.run_id,
            registration_sha256=sha256(reg_path),
            controller=spec['id'],
            prior_optical_prefix_mm=spec['probe_criteria']['prior_optical_prefix_mm'],
            event={},
            trace=[],
            camera=[],
            load=[],
            traction=[],
            captures={},
            moves=[],
            receipts={},
            review_sidecars={},
            scoring_sidecars={},
            error=None,
        )
        try:
            with base.dedicated(a):
                client, sim = base.connect(a)
                try:
                    w = term.Acquisition(client, sim, a, task, mode='full')
                    w.truth.strict = True
                    _episode(w, a, cfg, saved, r, plan)
                finally:
                    check(base.stop_simulation(client, sim) is not False, 'simulation stop refused')
        except Exception as exc:
            r['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            r['port_free'] = not base.listening()
            write(a.out / 'run.json', r)
        cases[case] = _score_case(args.out, case, rig, spec)
    summary = dict(
        protocol=spec['id'],
        registration_sha256=sha256(reg_path),
        passed=all(c['passed'] for c in cases.values()),
        cases=cases,
    )
    write(args.out / 'decision.json', summary)
    return summary


def _register_or_prepare(out):
    return register(out)


def run_dry_check():
    spec, plan = _load_and_verify_spec()
    return dict(
        mode='dry_run',
        protocol=spec['id'],
        order=spec['order'],
        predecessors_verified=len(spec['predecessors']),
        max_updates=plan['camera']['max_updates'],
        max_step_deg=plan['camera']['max_step_deg'],
        passed=True,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(parser)
    parser.set_defaults(host='127.0.0.1', port=24763)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--launch-simulator', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='verify protocol hashes and config offline')
    parsed = parser.parse_args()
    if parsed.dry_run:
        res = run_dry_check()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        raise SystemExit(0 if res['passed'] else 1)
    if not parsed.out or not parsed.launch_simulator:
        parser.error('--out and --launch-simulator are required unless --dry-run is set')
    out_summary = run_probe(parsed)
    print(json.dumps(out_summary, indent=2, ensure_ascii=False))
    raise SystemExit(0 if out_summary['passed'] else 1)
