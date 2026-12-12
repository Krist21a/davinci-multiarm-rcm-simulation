"""Offline regression for bilateral continuous support, selection and rate replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import bilateral_continuous_policy as policy
import run_bilateral_continuous_v1 as run
import verify_bilateral_continuous_v1 as audit

PILOT = run.manifest()


class SupportPolicy(unittest.TestCase):
    def test_interpolation_and_caps(self):
        for mm, shift in [(0.4, 3.15), (.50, 3.15), (.55, 3.2), (.6, 3.25), (.7, 3.25)]:
            self.assertEqual(policy.shift(3.25, mm*.001, -.1), shift)
        for h, offset in [(np.nan, -.1), (.0005, .1), (.0005, -.151), (0., -.15)]:
            with self.assertRaises(ValueError):
                policy.shift(3.25, h, offset)

    def test_prefer_equal_or_better_two_point_projection(self):
        plan = dict(current_mm=3.6, alternative_mm=3.2, current_ids=[1, 2], alternative_ids=[3, 4])
        self.assertEqual(policy.prefer_centre(plan), 3.2)
        for changes in [dict(current_ids=[1, 2, 3]), dict(alternative_ids=[4]),
                        dict(current_ids=[], alternative_ids=[4])]:
            self.assertEqual(policy.prefer_centre(dict(plan, **changes)), 3.6)
        for changes in [dict(alternative_ids=[4, 4]), dict(current_mm=3.)]:
            with self.assertRaises(ValueError):
                policy.prefer_centre(dict(plan, **changes))

    def test_rate_only_limits_vulnerable_unloading_after_recovery(self):
        for a, b, limit in [(1, 6, .005), (2, 2, .005), (6, 1, .005), (3, 2, .025), (2, 5, .025)]:
            observation = dict(psm1=list(range(a)), psm3=list(range(b)))
            for resumed, request, expected in [(False, -.1, .025), (True, .1, .025), (True, -.1, limit)]:
                self.assertEqual(policy.step_limit(.025, .005, resumed, observation, request), expected)
        with self.assertRaises(ValueError):
            policy.step_limit(.025, .05, True, observation, -.1)

    def test_opposed_depth_and_margin_on_both_edges(self):
        nodes = np.zeros((14, 24, 3))
        nodes[:, :, 1] = np.arange(14)[:, None]*.001
        nodes[:, :, 0] = np.arange(24)*.001
        contacts = {a:[dict(node=i, local_xyz=[0., 0., 0.], lower=-.00018, upper=.0002) for i in ids]
                    for a, ids in [('psm1', (26, 27, 28)), ('psm3', (43, 44, 45))]}
        def compute():
            return policy.supports(nodes, contacts, np.eye(3)[0], np.eye(3)[1], .0005)
        support = compute()
        for a, expected in [('psm1', [27, 28]), ('psm3', [43, 44])]:
            self.assertEqual([c['node'] for c in support[a]], expected)
            self.assertAlmostEqual(support[a][0]['margin_mm'], .05)
        for upper in (0., -.0001, np.nan, .00025, np.inf):
            contacts['psm1'][0]['upper'] = upper
            with self.assertRaises(ValueError):
                compute()

    def test_margin_is_second_strongest_in_the_worst_frame(self):
        samples = [dict(psm3=list(enumerate(values))) for values in ([.15,.13,.005], [.17,.08,.1])]
        self.assertAlmostEqual(audit.second_margin(samples, 'psm3'), .1)
        samples.append(dict(psm3=[(3, .25)]))
        self.assertEqual(audit.second_margin(samples, 'psm3'), 0.)

    def test_rate_replay_rejects_missing_measurements_and_changed_limits(self):
        cfg = run.base.load(run.live.tension.SPEC)
        d = dict(control=cfg)
        support = dict.fromkeys(audit.ARMS, [(4, .02), (8, .03)])
        record = audit.prior.tension.decision(dict(cfg, max_step_mm=.005), 'feedback', .1, .12)
        record.update(step_limit_mm=.005, deep={a:[dict(node=i, margin_mm=m) for i,m in observations]
                                               for a, observations in support.items()})
        self.assertEqual(audit.rate(d, record, support, True, .1, .12), (.095, True))
        for change in [dict(step_limit_mm=.025), dict(after_mm=.08)]:
            with self.assertRaises(ValueError):
                audit.rate(d, dict(record, **change), support, True, .1, .12)
        record['deep']['psm1'][1]['margin_mm'] = .05
        with self.assertRaises(ValueError):
            audit.rate(d, record, support, True, .1, .12)


def pilots():
    return [dict(name=name, continuous_pass=True, completed=True, released=True, signal_hit=True,
                 replicated=name == 'nominal', psm3_second_margin_mm=m)
            for name, m in zip(PILOT['cases'], (0., .03, .07, .08))]


class RegistrationAndScores(unittest.TestCase):
    def test_fixed_pilot_source_and_separate_controls(self):
        self.assertEqual(PILOT['offsets'], dict(nominal=0, offset_0=0, offset_1=-.1, offset_2=-.15))
        for name in list(PILOT['cases'])[1:]:
            grip, recovery = run.settings(PILOT, name)
            self.assertEqual((grip['layer_m'], grip['friction']), (.0005, .4))
            self.assertEqual(grip['arms']['psm1']['depth_mm'], 2.5)
            self.assertEqual(recovery['scenarios'][name]['offset_v_mm'], -.4)
            self.assertEqual(recovery['attempts'], 1)
        self.assertEqual(len(PILOT['study']['holdouts']), 2)

    def test_weakest_second_margin_then_shortest_offset(self):
        rows, offsets = pilots(), PILOT['offsets']
        self.assertEqual(run.select(rows, offsets), -.15)
        rows[-1]['psm3_second_margin_mm'] = .07
        self.assertEqual(run.select(rows, offsets), -.10)
        rows[-2]['continuous_pass'] = False
        self.assertEqual(run.select(rows, offsets), -.15)
        for r in rows[1:]:
            r['continuous_pass'] = False
        self.assertIsNone(run.select(rows, offsets))

    def test_cannot_select_missing_cases_or_unsupported_candidates(self):
        for update in [dict(released=False), dict(signal_hit=False), dict(psm3_second_margin_mm=0.),
                       dict(psm3_second_margin_mm=np.inf)]:
            rows = pilots()
            rows[1].update(update)
            with self.assertRaises(ValueError):
                run.select(rows, PILOT['offsets'])
        with self.assertRaises(ValueError):
            run.select(pilots()[:-1], PILOT['offsets'])
        rows = pilots()
        rows[0]['replicated'] = False
        with self.assertRaises(ValueError):
            run.select(rows, PILOT['offsets'])

    def test_one_dropped_frame_fails_even_after_successful_release(self):
        row = dict(initial_grip=True, physical_recovery=dict(retained=8), primary='slip',
                   signal_hit=True, completed=True, released=True, multi_pass=True,
                   hold=dict(psm1=dict(min_deep=2), psm3=dict(min_deep=1)),
                   closures=4, continuous_pass=False)
        counts = audit.tally([row])
        self.assertEqual(counts['released'], 1)
        self.assertEqual(counts['continuous_pass'], 0)
        self.assertEqual(counts['two_deep'], dict(psm1=1, psm3=0))
        with self.assertRaisesRegex(ValueError, 'intermittent'):
            audit.tally([dict(row, continuous_pass=True)])
        with self.assertRaisesRegex(ValueError, 'primary'):
            audit.tally([dict(row, primary='weak')])

    def test_do_not_merge_new_pairs_with_development_results(self):
        previous = run.base.load(run.PARENT)['cases']
        rows = []
        for r in previous:
            name = r['name']
            rows.append(dict(name=name, group='control' if r['control'] else 'development',
                             replicated=True, primary='slip', initial_grip=True, physical_recovery=dict(ok=True),
                             released=True, completed=True, multi_pass=True, signal_hit=True,
                             continuous_pass=True, closures=4, previous_released=True,
                             previous_continuous=all(r['hold'][a]['min_deep'] >= 2 for a in audit.ARMS),
                             prefix=r['prefix'], offset_v_mm=r['offset_v_mm'],
                             hold=dict(psm1=dict(min_deep=2), psm3=dict(min_deep=2))))
        for group in ('new_a', 'new_b'):
            for sign, suffix in [(1, 'plus'), (-1, 'minus')]:
                new = deepcopy(rows[4])
                new.update(name=group+'_'+suffix, group='holdout', offset_v_mm=sign*.35,
                           continuous_pass=False, previous_continuous=None)
                new['hold']['psm1']['min_deep'] = 1
                rows.append(new)
        batch = dict(stage='comparison', cases={r['name']:{} for r in rows})
        report = audit.summarize(rows, batch)
        self.assertEqual(report['development']['continuous_pass'], 16)
        self.assertTrue(report['development_target_met'])
        self.assertEqual(report['holdout']['scheduled'], 4)
        self.assertFalse(report['holdout_target_met'])
        rows[-1]['prefix'] = {}
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            audit.summarize(rows, batch)


if __name__ == '__main__':
    unittest.main()
