"""Offline checks for placement selection, verified support and fourth-cut bounds."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_initial_cut_v1 as run
import verify_bilateral_initial_v1 as pilot
import verify_bilateral_initial_cut_v1 as verify
import verify_bilateral_initial_alternate_v1 as diagnostic


class InitialPlacement(unittest.TestCase):
    def test_alternate_is_only_the_second_ranked_development_pair(self):
        spec = diagnostic.run
        batch = spec.manifest()
        first = run.manifest()
        self.assertEqual(batch['comparison_sha256'], run.parent.digest(first))
        self.assertEqual(set(batch['cases']), {'nominal', 'unchanged', spec.PLUS, spec.MINUS})
        self.assertEqual(batch['placements']['unchanged'], first['placements'][spec.MINUS])
        self.assertEqual(batch['cases']['unchanged'], first['cases'][spec.MINUS])
        for name in (spec.PLUS, spec.MINUS):
            self.assertEqual(batch['cases'][name], first['cases'][name])
            self.assertEqual(batch['placements'][name]['offset_mm'], -.30)
        cases = pilot.read(run.RESULTS/'pilot.json')['cases']
        with self.assertRaises(ValueError):
            spec.runner_up(cases[:-1])

    def test_evidence_matches_registrations(self):
        for name, source, expected in [('pilot', run.pilot, {'deep': -.25, 'thin': None}),
                                       ('reverse', run.reverse, {'thin': -.1})]:
            batch = source.manifest()
            report = pilot.read(run.RESULTS/(name+'.json'))
            self.assertEqual(report['batch_sha256'], run.parent.digest(batch))
            self.assertEqual(report['verifier_sha256'], pilot.sha(Path(pilot.__file__)))
            self.assertEqual(pilot.select(report['cases'], batch), expected)
            self.assertEqual(report['selected_mm'], expected)
            for row in report['cases']:
                self.assertEqual(row['hold']['frames'], 129)
                for arm in pilot.ARMS:
                    self.assertGreaterEqual(row['initial'][arm]['transport_mm'], .16)
                    self.assertGreaterEqual(row['initial'][arm]['persistent'], 3)

    def test_one_bad_frame_is_not_a_pass(self):
        batch = run.pilot.manifest()
        cases = pilot.read(run.RESULTS/'pilot.json')['cases']
        row = next(r for r in cases if r['name']=='thin_0_0')
        self.assertEqual(row['hold']['psm1']['first_below_two'], 7)
        self.assertEqual(row['hold']['psm1']['below_two_steps'], 122)
        row['qualified'] = True
        with self.assertRaises(ValueError):
            pilot.select(cases, batch)
        row['qualified'] = False
        for incomplete in [cases[:-1], cases+[cases[-1]]]:
            with self.assertRaises(ValueError):
                pilot.select(incomplete, batch)

    def test_worst_layer_and_tie_break(self):
        batch = run.pilot.manifest()
        cases = pilot.read(run.RESULTS/'pilot.json')['cases']
        for r in cases:
            if r['family']=='deep' and r['qualified']:
                r['hold']['psm1']['second_margin_mm'] = .04
        self.assertEqual(pilot.select(cases, batch)['deep'], -.2)
        next(r for r in cases if r['name']=='deep_0_1')['hold']['psm1']['second_margin_mm'] = .03
        self.assertEqual(pilot.select(cases, batch)['deep'], -.25)
        next(r for r in cases if r['name']=='deep_1_1')['released'] = False
        with self.assertRaises(ValueError):
            pilot.select(cases, batch)

    def test_thickness_and_depth_dependence(self):
        values = dict(thin=-.1, deep=-.25)
        for layer, depth, expected in [(.5, 2.5, -.1), (.525, 3.2, -.05), (.55, 3.2, 0.),
                                       (.6, 3.2, 0.), (.65, 3.4, 0.), (.625, 3.5, -.125),
                                       (.50, 3.5, -.175), (.50, 3.6, -.25), (.70, 3.6, -.25)]:
            self.assertEqual(run.shift(layer*.001, depth, values), expected)
        for layer, depth in [(0., 3.2), (.6, np.nan), (np.inf, 3.2)]:
            with self.assertRaises(ValueError):
                run.shift(layer*.001, depth, values)

    def test_preserve_original_cases_and_signed_pairs(self):
        before = run.pilot.baseline()
        after = run.manifest()
        self.assertEqual(len(before['cases']), 24)
        self.assertEqual(len(after['cases']), 28)
        for name, case in before['cases'].items():
            self.assertEqual(case, after['cases'][name])
            self.assertEqual(run.parent.settings(before, name), run.parent.settings(after, name))
        for name, pos in after['cases'].items():
            if name.endswith('_plus'):
                other = name[:-4]+'minus'
                self.assertEqual(after['placements'][name]['offset_mm'], after['placements'][other]['offset_mm'])
                self.assertEqual(pos['offset_v_mm'], -after['cases'][other]['offset_v_mm'])
        for name in before['prior']['study']['controls']:
            self.assertEqual(after['placements'][name]['offset_mm'], 0.)

    def test_interpolation_verified_independently(self):
        b = run.manifest()
        for name in b['cases']:
            grip, _ = run.parent.settings(b, name)
            d = dict(grip=grip, placement=b['placements'][name])
            verify.check_offset(d, b)
            with self.assertRaises(ValueError):
                verify.check_offset(dict(d, placement=dict(offset_mm=.1)), b)


class FourthApproach(unittest.TestCase):
    def setUp(self):
        self.v = np.array([0., 1., 0.])
        self.points = np.zeros((4, 3))
        self.points[:, 0] = np.array([0., -.028, -.010, .044])*.001

    def test_inward_motion_keeps_original_with_full_checks(self):
        p = self.points
        target, rec = run.endpoint(*p[:3], self.v, 2.)
        self.assertTrue(run.original_endpoint(*p[:3], self.v, 2.)[1]['refreshed'])
        self.assertTrue(rec['returning'])
        self.assertFalse(rec['refreshed'])
        self.assertTrue(np.array_equal(p[0], target))
        rec.update(tip_m=[0., 0., 0.], original_drift_mm=.044, residual_mm=.044, tip_error_mm=.044)
        self.assertTrue(np.array_equal(verify.check_fourth(p, self.v, 2., rec), target))
        for changed in [dict(returning=False), dict(refreshed=True), dict(forecast_mm=.04),
                        dict(target_m=p[2].tolist()), dict(tip_m=[.0001, 0., 0.]), dict(tip_error_mm=.04)]:
            with self.assertRaises(ValueError):
                verify.check_fourth(p, self.v, 2., dict(rec, **changed))

    def test_stale_before_advance_still_stops(self):
        p = self.points
        p[1, 0], p[2, 0] = -.0001, -.00005
        with self.assertRaisesRegex(ValueError, 'stale before advance'):
            run.endpoint(*p[:3], self.v, 2.)

    def test_small_forecast_cannot_cover_later_overshoot(self):
        p = self.points
        p[:, 0] = np.array([0., .024, .019, .056])*.001
        target, rec = run.endpoint(*p[:3], self.v, 2.)
        rec.update(tip_m=[.000004, 0., 0.], original_drift_mm=.056, residual_mm=.056, tip_error_mm=.052)
        self.assertTrue(np.array_equal(verify.rejected_unmodified(p, rec), target))
        with self.assertRaises(ValueError):
            verify.check_fourth(p, self.v, 2., rec)
        for change in [dict(refreshed=True), dict(returning=True), dict(forecast_mm=.055),
                       dict(tip_error_mm=.044), dict(target_m=p[2].tolist())]:
            with self.assertRaises(ValueError):
                verify.rejected_unmodified(p, dict(rec, **change))
        p[3, 0] = .000047
        with self.assertRaises(ValueError):
            verify.rejected_unmodified(p, dict(rec, original_drift_mm=.047, residual_mm=.047, tip_error_mm=.043))

    def test_measured_overshoot_is_not_excused(self):
        p = self.points
        _, rec = run.endpoint(*p[:3], self.v, 2.)
        rec.update(tip_m=[-.000007, 0., 0.], original_drift_mm=.044, residual_mm=.044, tip_error_mm=.051)
        with self.assertRaises(ValueError):
            verify.check_fourth(p, self.v, 2., rec)
        p[3, 0] = .000051
        rec.update(tip_m=[.000007, 0., 0.], original_drift_mm=.051, residual_mm=.051, tip_error_mm=.044)
        with self.assertRaises(ValueError):
            verify.check_fourth(p, self.v, 2., rec)

    def test_outward_motion_or_small_forecast_preserves_original(self):
        for before, after in [(.015, .03), (.003, .002), (-.012, .012)]:
            p = self.points
            p[1:3, 0] = np.array([before, after])*.001
            original, record = run.original_endpoint(*p[:3], self.v, 2.)
            actual, observed = run.endpoint(*p[:3], self.v, 2.)
            self.assertEqual(record, observed)
            self.assertTrue(np.array_equal(original, actual))


class TwoWindowScoring(unittest.TestCase):
    def test_alternate_cannot_replace_primary_stop(self):
        path = run.RESULTS/'summary.json'
        evidence = pilot.read(run.RESULTS/'alternate.json')
        self.assertEqual(evidence['comparison_sha256'], pilot.sha(path))
        self.assertEqual(evidence['batch_sha256'], run.parent.digest(diagnostic.run.manifest()))
        self.assertEqual(evidence['verifier_sha256'], pilot.sha(Path(diagnostic.__file__)))
        original = {r['name']: r for r in pilot.read(path)['cases']}
        rows = evidence['cases']
        counts = diagnostic.summarize(rows, original)
        self.assertEqual(counts['alternate']['both_pass'], 2)
        self.assertEqual(counts['alternate']['strict_both'], 1)
        self.assertFalse(original[diagnostic.run.MINUS]['released'])
        next(r for r in rows if r['name']=='unchanged')['phase'] = 'complete'
        with self.assertRaises(ValueError):
            diagnostic.summarize(rows, original)

    def test_archived_denominators_and_sources(self):
        report = pilot.read(run.RESULTS/'summary.json')
        batch = run.manifest()
        self.assertEqual(report['batch_sha256'], run.parent.digest(batch))
        self.assertEqual(report['verifier_sha256'], pilot.sha(Path(verify.__file__)))
        rows = report['cases']
        counts = verify.summarize(rows, batch)
        for name, value in counts.items():
            self.assertEqual(report[name], value)
        self.assertEqual(counts['development']['both_pass'], 15)
        self.assertEqual(counts['holdout']['both_pass'], 1)
        self.assertFalse(counts['progress'])
        with self.assertRaises(ValueError):
            verify.summarize(rows[:-1], batch)
        rows[-1]['prefix']['sha256'] = 'changed'
        with self.assertRaises(ValueError):
            verify.summarize(rows, batch)

    def test_second_depth_includes_the_closure_and_both_edges(self):
        u, v = np.eye(3)[:2]
        grid = np.zeros((14, 24, 3))
        grid[:, :, 0] = np.arange(24)*.001
        grid[:, :, 1] = np.arange(14)[:, None]*.001
        frame = dict(contacts={a: [dict(node=i) for i in ids] for a, ids in
                               [('psm1', (2, 3, 4)), ('psm3', (19, 20, 21))]})
        data = dict(checkpoints={'closed': frame}, monitor=[frame]*(verify.START+1))
        nodes = np.repeat(grid[None, ...], verify.START+1, axis=0)
        grid[0, 3, 0] = .0024
        nodes[-1, 0, 20, 0] = .0206
        pre = dict(frames=286, psm1=dict(below_two_steps=1), psm3=dict(below_two_steps=0))
        post = dict(frames=1, start_frame=285, psm1=dict(below_two_steps=0), psm3=dict(below_two_steps=1))
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            np.savez(folder/'psm1_closed.npz', nodes=grid.reshape(-1, 3))
            verify.second_depth(folder, data, nodes, u, v, pre, post)
            self.assertAlmostEqual(pre['psm1']['min_second_depth_mm'], 2.4)
            self.assertEqual(pre['psm1']['min_second_index'], 0)
            self.assertAlmostEqual(post['psm3']['min_second_depth_mm'], 2.4)
            post['psm3']['below_two_steps'] = 0
            with self.assertRaises(ValueError):
                verify.second_depth(folder, data, nodes, u, v, pre, post)

    def test_overclaims_and_noncompletions(self):
        hold = dict(psm1=dict(min_deep=2), psm3=dict(min_deep=4))
        row = dict(initial_grip=True, pre=dict(deepcopy(hold), frames=286), pre_pass=True, hold=hold, primary='weak',
                   released=True, physical_recovery={'retained': 5}, signal_hit=True, closures=4,
                   continuous_pass=True, both_pass=True, completed=False)
        score = verify.tally([row])
        self.assertEqual((score['both_pass'], score['strict_both']), (1, 0))
        for changes in [dict(pre_pass=False), dict(physical_recovery=None), dict(closures=3),
                        dict(released=False), dict(signal_hit=False), dict(completed=True)]:
            with self.assertRaises(ValueError):
                verify.tally([dict(row, **changes)])
        low = deepcopy(row)
        low['pre']['psm1']['min_deep'] = 1
        with self.assertRaises(ValueError):
            verify.tally([low])
        low.update(pre_pass=False, both_pass=False)
        stop = dict(row, released=False, closures=3, continuous_pass=False, both_pass=False)
        score = verify.tally([row, low, stop])
        self.assertEqual((score['scheduled'], score['pre_pass'], score['continuous_pass'], score['both_pass']),
                         (3, 2, 2, 1))


if __name__ == '__main__':
    unittest.main()
