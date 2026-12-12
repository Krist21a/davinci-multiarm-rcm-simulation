"""Phase 2.12 measured compression, bounded unloading and paired selection."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_reserve_v1 as run
import verify_bilateral_reserve_v1 as audit
import verify_bilateral_reserve_stress_v1 as stress
import verify_bilateral_reserve_path_v1 as motion
import run_bilateral_reserve_guard_v1 as guard
import verify_bilateral_reserve_guard_v1 as guard_audit


class Intervention(unittest.TestCase):
    def test_second_strongest_compression_in_mm(self):
        layer = .000625
        cutoff = .0625
        self.assertFalse(run.marginal([], layer))
        self.assertFalse(run.marginal([.01], layer))
        self.assertFalse(run.marginal([.09, .001, cutoff], layer))
        self.assertTrue(run.marginal([np.nextafter(cutoff, 0), .09, .001], layer))
        self.assertTrue(run.marginal([.06, .12], layer))
        self.assertFalse(run.marginal([.06, .12], .00055))
        for values, thickness in (([.1, 0.], layer), ([.1, .3125], layer), ([np.nan], layer),
                                  ([.1, np.inf], layer), ([.1, .1], 0.), ([], np.nan)):
            with self.assertRaises(ValueError):
                run.marginal(values, thickness)

    def test_late_rate_does_not_relax_any_other_limit(self):
        cfg = dict(target=.11, deadband=.002, max_step_mm=.025)
        for k in (25, 28):
            self.assertEqual(run.unloading(True, 3, k, .05, .12, cfg), .0125)
            self.assertEqual(run.unloading(True, 3, k, .05, .12, dict(cfg, max_step_mm=.005)), .005)
        for inputs in ((False, 3, 25, .04, .12), (True, 4, 25, .04, .12),
                       (True, 3, 22, .04, .12), (True, 3, 25, np.nextafter(.05, 1), .12),
                       (True, 3, 25, .04, .111), (True, 3, 28, .04, .09)):
            self.assertEqual(run.unloading(*inputs, cfg), .025)
        for pull, strain in ((np.nan, .12), (.05, np.inf)):
            with self.assertRaises(ValueError):
                run.unloading(True, 3, 28, pull, strain, cfg)

    def test_replay_checks_the_inherited_smaller_limit_and_actual_command(self):
        cfg = dict(target=.11, deadband=.002, max_step_mm=.025, gain_mm=6., pull_bounds_mm=[0., .2])
        d = dict(control=cfg, reserve=dict(rate_active=True))
        frame = dict(pull_mm=.04, strain=.12, closures=3, tick=25)
        support = {a: [(1, .10), (2, .08)] for a in audit.ARMS}
        deep = {a: [dict(node=i, margin_mm=x) for i, x in row] for a, row in support.items()}
        item = audit.prior.tension.decision(dict(cfg, max_step_mm=.005), 'feedback', .04, .12)
        item.update(deep=deep, reserve_limit_mm=.0125, step_limit_mm=.005)
        self.assertEqual(audit.rate(d, item, support, True, frame), (item['after_mm'], .005))
        for changed in (dict(step_limit_mm=.0125), dict(reserve_limit_mm=.025), dict(after_mm=.02),
                        dict(deep=dict(deep, psm1=deep['psm1'][:1]))):
            with self.assertRaises(ValueError):
                audit.rate(d, dict(item, **changed), support, True, frame)

    def test_worker_restores_parent_even_on_error(self):
        cls, fn = run.parent.Trial, run.prior.previous.endpoint
        with patch.object(run.parent, 'worker', side_effect=ValueError('abort')):
            with self.assertRaisesRegex(ValueError, 'abort'):
                run.worker(24780, [])
        self.assertIs(run.parent.Trial, cls)
        self.assertIs(run.prior.previous.endpoint, fn)


class Comparison(unittest.TestCase):
    def test_first_crossing_uses_active_steps_not_pause_frames(self):
        active = dict(stage='active')
        d = dict(phase='align_9', inward=[1., 0., 0.],
                 monitor=[active]*285+[dict(stage='pause')]*9+[active]*89)
        positions = np.zeros((383, 14, 24, 3))
        positions[9+371:, :, :, 2] = -.00005
        positions[-1, :, :, 2] = -.00006
        fourth = audit.fourth(d, positions, np.array([0., 1., 0.]))
        self.assertEqual(fourth['first_exceeded_step'], 372)
        self.assertEqual(fourth['before_open_mm'], 0.)
        self.assertAlmostEqual(fourth['after_open_mm'], .06)
        self.assertAlmostEqual(fourth['normal_drift_mm'], -.06)
        self.assertNotIn('tip_error_mm', fourth)

    def test_select_single_then_worst_error_then_order(self):
        modes = run.base.load(run.SPEC)['modes']
        groups = {k: [dict(source=i, group=k, reserve_pass=True,
                           fourth=dict(after_open_mm=.01, residual_mm=.02, tip_error_mm=.03))
                      for i in range(4)] for k in modes}
        rows = sum(groups.values(), [])
        self.assertEqual(run.select(rows, modes), 'reserve')
        groups['reserve'][0]['fourth']['after_open_mm'] = .04
        self.assertEqual(run.select(rows, modes), 'rate')
        groups['rate'][3]['reserve_pass'] = False
        self.assertEqual(run.select(rows, modes), 'reserve')
        groups['reserve'][2]['reserve_pass'] = False
        self.assertEqual(run.select(rows, modes), 'combined')
        groups['combined'][0]['reserve_pass'] = False
        self.assertIsNone(run.select(rows, modes))
        with self.assertRaises(ValueError):
            run.select(rows[:-1], modes)
        with self.assertRaises(ValueError):
            run.select(rows[:-1]+[rows[-2]], modes)
        for value in (.05, np.inf):
            groups['baseline'][1]['fourth']['tip_error_mm'] = value
            with self.assertRaises(ValueError):
                run.select(rows, modes)

    def test_rate_comparison_matches_the_decision_frame_inclusively(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [dict(name=n, prefix='same', setup={}, feedback=dict(slowed=[351]))
                    for n in ('rate', 'baseline')]
            material = np.zeros((353, 3))
            for row in rows:
                folder = root/row['name']
                folder.mkdir()
                monitor = [dict(stage='pause')]+[dict(stage='active')]*352
                run.base.write(folder/'result.json', dict(monitor=monitor))
                np.savez(folder/'support.npz', nodes=material, tcp=material)
            path = root/'rate'/'support.npz'
            material[352] = 1.
            np.savez(path, nodes=material, tcp=material)
            self.assertEqual(audit.match_rate(root, *rows), 351)
            material[351] = 1.
            np.savez(path, nodes=np.zeros_like(material), tcp=material)
            with self.assertRaisesRegex(ValueError, 'before first rate decision'):
                audit.match_rate(root, *rows)


class Evidence(unittest.TestCase):
    def test_archive_trigger_counts_do_not_augment_new_trials(self):
        report = audit.read(run.RESULT)
        entry = report['archive_entry']
        self.assertEqual(set(entry), {r['name'] for r in audit.read(run.REFERENCE)['cases']})
        triggered = {k for k, v in entry.items() if v['marginal']}
        self.assertEqual(triggered, {r['source'] for r in report['cases'] if r['group'] == 'baseline'})
        for row in entry.values():
            self.assertEqual(row['second_fraction'] is None, row['deep'] < 2)
            self.assertEqual(row['marginal'], row['deep'] >= 2 and row['second_fraction'] < .1)
        self.assertGreater(entry['new_b_plus']['second_fraction'], .10)

    def test_replay_tables_and_registered_sources(self):
        import csv
        development = audit.read(run.RESULT)
        for stage in ('factorial', 'stress'):
            comparison = stage == 'factorial'
            path = run.RESULT if comparison else run.RESULT.with_name('stress.json')
            report = audit.read(path)
            verifier = audit if comparison else stress
            batch = run.manifest(None if comparison else run.RESULT)
            expected = 20 if comparison else 12
            self.assertEqual(report['id'], 'bilateral_reserve_v1')
            self.assertEqual(report['stage'], stage)
            self.assertTrue(report['evidence_verified'])
            self.assertEqual(report['verifier_sha256'], audit.sha(Path(verifier.__file__)))
            self.assertEqual(report['batch_sha256'], run.parent.digest(batch))
            self.assertEqual(report['parent_sha256'], audit.sha(run.REFERENCE))
            self.assertEqual(report['development_sha256'], None if comparison else audit.sha(run.RESULT))
            rows = report['cases']
            self.assertEqual(len(rows), expected)
            self.assertEqual(report['reproduced'], 8 if comparison else 4)
            for k, value in verifier.summarize(rows, batch).items():
                self.assertEqual(value, report[k])
            with path.with_suffix('.csv').open(encoding='utf-8', newline='') as f:
                portable = list(csv.DictReader(f))
            self.assertEqual(portable, [{k: '' if v is None else str(v) for k, v in verifier.flat_row(r).items()}
                                        for r in rows])
            if not comparison:
                self.assertEqual(report['scorer_sha256'], development['verifier_sha256'])
                self.assertEqual(report['development_selected'], development['selected'])
                self.assertEqual(report['diagnostic_only'], development['selected'] is None)
                variant = development['selected'] or 'reserve'
                self.assertEqual({row['variant'] for row in rows}, {variant})
                self.assertEqual(set(report['groups']), {'near', 'fresh'})
                self.assertEqual(sorted(p['perturb_mm'] for p in batch['placements'].values()),
                                 [-.025]*2+[0.]*8+[.025]*2)
            with self.assertRaises(ValueError):
                verifier.summarize(rows[:-1], batch)

    def test_no_credit_before_injection_or_for_partial_following(self):
        report = audit.read(run.RESULT.with_name('stress.json'))
        batch = run.manifest(run.RESULT)
        rows = report['cases']
        self.assertEqual(report['groups']['fresh']['scheduled'], 4)
        self.assertEqual(report['groups']['fresh']['preload_stops'], 2)
        self.assertEqual(report['groups']['fresh']['physical_recovery'], 2)
        early = [r for r in rows if r['phase'] == 'preload']
        self.assertEqual(len(early), 2)
        self.assertEqual(early[0]['prefix'], early[1]['prefix'])
        for row in early:
            self.assertLess(row['initial']['psm3']['transport_mm'], .16)
            self.assertGreaterEqual(row['preload_only']['psm3']['min_deep'], 2)
            for change in (dict(signal_hit=True), dict(physical_recovery=True), dict(closures=1),
                           dict(pre_pass=True), dict(reserve_pass=True), dict(fourth={})):
                with self.assertRaises(ValueError):
                    stress.check_refusal(dict(row, **change), batch)
            bad = deepcopy(row)
            bad['initial']['psm3']['transport_mm'] = .16
            with self.assertRaises(ValueError):
                stress.check_refusal(bad, batch)

    def test_excursions_and_missing_approaches_remain_visible(self):
        path = audit.read(run.RESULT.with_name('path.json'))
        self.assertTrue(path['post_hoc'])
        self.assertEqual(path['verifier_sha256'], audit.sha(Path(motion.__file__)))
        self.assertEqual(path['steps'], list(range(356, 375)))
        for key, name in [('factorial', 'summary.json'), ('stress', 'stress.json')]:
            group = path[key]
            report = audit.read(run.RESULT.with_name(name))
            self.assertEqual(group['report_sha256'], audit.sha(run.RESULT.with_name(name)))
            self.assertEqual(motion.summarize(report, group['cases']), group['counts'])
        self.assertEqual(group['counts']['fresh']['observed'], 2)
        self.assertEqual(group['counts']['near']['reserve_and_entire_approach'], 1)
        row = next(r for r in group['cases'] if r['name'] == 'near_e_minus')
        self.assertEqual(row['exceeded_steps'], list(range(367, 373)))
        self.assertTrue(row['released'] and row['advanced_after_excursion'])
        row['exceeded_steps'] = []
        with self.assertRaises(ValueError):
            motion.summarize(report, group['cases'])
        with self.assertRaises(ValueError):
            motion.classify(dict(phase='preload'), [0.]*19)

    def test_altered_or_missing_development_cannot_select_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(4):
                report = audit.read(run.RESULT)
                if i == 0:
                    report['selected'] = 'baseline'
                elif i == 1:
                    report['cases'].pop()
                elif i == 2:
                    report['evidence_verified'] = False
                else:
                    report['batch_sha256'] = 'changed'
                path = Path(tmp)/f'altered{i}.json'
                run.base.write(path, report)
                with self.assertRaises(ValueError):
                    run.manifest(path)

    def test_no_credit_for_an_unreleased_or_marginal_case(self):
        rows = audit.read(run.RESULT)['cases']
        batch = run.manifest()
        cases = {r['name']: r for r in rows}
        baseline = [r for r in rows if r['group'] == 'baseline']
        self.assertEqual(audit.tally(baseline)['both_pass'], 2)
        self.assertEqual(audit.tally(baseline)['reserve_pass'], 0)
        for key, fields in [('nominal', dict(support_sha256='edited')),
                            ('baseline_trial_e_minus', dict(released=True)),
                            ('baseline_trial_f_plus', dict(closures=4)),
                            ('baseline_trial_e_plus', dict(reserve_pass=True)),
                            ('reserve_trial_e_plus', dict(reserve_correction=False)),
                            ('rate_trial_e_plus', dict(variant='combined')),
                            ('rate_trial_e_minus', dict(marginal=False))]:
            changed = dict(cases[key], **fields)
            with self.assertRaises(ValueError):
                audit.summarize([changed if r['name'] == key else r for r in rows], batch)
        for field in ('tip_error_mm', 'residual_mm', 'after_open_mm'):
            changed = deepcopy(rows)
            next(r for r in changed if r['name'] == 'reserve_trial_e_plus')['fourth'][field] = .05
            with self.assertRaises(ValueError):
                audit.summarize(changed, batch)


class ApproachGuard(unittest.TestCase):
    def test_veto_latches_a_transient_peak_including_equality(self):
        points = np.zeros((19, 3))
        points[-1, 2] = .00004
        self.assertFalse(guard.observation(points)['veto'])
        for index in (1, 11, 18):
            with self.subTest(index=index):
                trace = points.copy()
                trace[index, 1:] = [0., -.00005]
                state = guard.observation(trace)
                self.assertTrue(state['veto'])
                self.assertEqual(state['first_step'], 356+index)
                self.assertEqual(state, guard_audit.classify((np.linalg.norm(trace, axis=1)*1000).tolist()))
                self.assertFalse(guard.observation(trace*.99)['veto'])
        for invalid in (points[:-1], points[:, :2], np.full_like(points, np.nan)):
            with self.assertRaises(ValueError):
                guard.observation(invalid)

    def test_registered_guard_cases_and_unchanged_clear_traces(self):
        evidence = audit.read(guard.STRESS.with_name('guard.json'))
        sources = {r['name']: r for r in audit.read(guard.STRESS)['cases']}
        paths = {r['name']: r for r in audit.read(guard.PATHS)['stress']['cases']}
        self.assertEqual(evidence['batch_sha256'], run.parent.digest(guard.manifest()))
        self.assertEqual(evidence['verifier_sha256'], audit.sha(Path(guard_audit.__file__)))
        self.assertEqual(evidence['stress_sha256'], audit.sha(guard.STRESS))
        self.assertEqual(evidence['paths_sha256'], audit.sha(guard.PATHS))
        rows = evidence['cases']
        counts = guard_audit.summarize(rows, sources, paths)
        self.assertTrue(counts['target_met'])
        self.assertEqual(counts['changed'], ['near_e_minus'])
        for k, v in counts.items():
            self.assertEqual(evidence[k], v)
        for r in rows:
            bad = dict(r, released=True) if r['veto'] else dict(r, support_sha256='different')
            with self.assertRaises(ValueError):
                guard_audit.summarize([bad if x == r else x for x in rows], sources, paths)
        with self.assertRaises(ValueError):
            guard_audit.summarize(rows[1:], sources, paths)


if __name__ == '__main__':
    unittest.main()
