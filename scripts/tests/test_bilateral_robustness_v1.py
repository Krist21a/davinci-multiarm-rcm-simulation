"""Offline checks for the deterministic Phase 2.5 mechanical screen."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_robustness_v1 as grid
import verify_bilateral_robustness_v1 as audit

SPEC = grid.base.load(grid.SPEC)
GRIP = grid.base.load(grid.live.grip.SPEC)
RECOVERY = grid.base.load(grid.live.SPEC)


class MatrixTests(unittest.TestCase):
    def test_protocol_inputs_stay_independent(self):
        self.assertEqual(len(SPEC['cases']), 12)
        self.assertEqual((GRIP['layer_m'], GRIP['friction'], GRIP['arms']['psm1']['depth_mm']),
                         (.0006, .7, 3.2))
        combinations = set()
        for name, case in SPEC['cases'].items():
            grip, recovery = grid.settings(SPEC, name)
            expected = deepcopy(GRIP)
            if 'depth_mm' in case:
                expected['arms']['psm1']['depth_mm'] = case['depth_mm']
            for key in ('layer_m', 'friction'):
                if key in case:
                    expected[key] = case[key]
            self.assertEqual(grip, expected)
            for key in RECOVERY.keys()-{'scenarios', 'injection_after_step'}:
                self.assertEqual(recovery[key], RECOVERY[key])
            cmd = recovery['scenarios'][name]
            self.assertEqual(set(recovery['scenarios']), {name})
            combinations.add((grip['layer_m'], grip['friction'], grip['arms']['psm1']['depth_mm'],
                              recovery['injection_after_step'], str(cmd)))
        self.assertEqual(len(combinations), 12)

    def test_no_gate_or_two_factor_overrides(self):
        for changes in [dict(depth_min_mm=1.), dict(friction=.6, layer_m=.0005),
                        dict(review=4), dict(open_rad=.1), dict(fault='nominal', depth_mm=2.)]:
            altered = deepcopy(SPEC)
            altered['cases']['drop_2'].update(changes)
            with self.assertRaises((ValueError, KeyError)):
                grid.settings(altered, 'drop_2')

    def test_no_cross_case_state(self):
        g, r = grid.settings(SPEC, 'slip_minus')
        g['arms']['psm3']['close_rad'] = .5
        r['scenarios']['slip_minus']['arm'] = 'psm3'
        fresh, control = grid.settings(SPEC, 'slip_plus')
        self.assertEqual(fresh, GRIP)
        self.assertEqual(control['scenarios']['slip_plus'], RECOVERY['scenarios']['slip'])

    def test_interventions_only_at_parked_entrance(self):
        for n, step in enumerate((214, 285, 356), 1):
            _, cfg = grid.settings(SPEC, f'drop_{n}')
            self.assertEqual(cfg['injection_after_step'], step)
        broken = deepcopy(SPEC)
        broken['review_end_steps']['2'] -= 1
        with self.assertRaises(ValueError):
            grid.settings(broken, 'drop_2')


class EvidenceTests(unittest.TestCase):
    def test_prior_evidence_and_source_pins(self):
        batch = grid.manifest()
        audit.check_sources(batch)
        batch['screen']['cases']['depth_250']['depth_mm'] = 3.2
        with self.assertRaisesRegex(ValueError, 'registered grid'):
            audit.check_sources(batch)

    def test_unapplied_challenge_is_blank_in_export(self):
        r = dict(name='depth_250', depth_mm=2.5, layer_mm=.6, friction=.7, fault='drop', initial_grip=False,
                 completed=False, closures=0, tears=0, monitored_steps=0, initial={'psm1': dict(count=6)},
                 rejection='depth', recovery=None, challenge=None)
        row = audit.flat_row(r)
        self.assertIsNone(row['challenge_detected'])
        self.assertIsNone(row['recovery_transport_mm'])
        self.assertIsNone(row['psm1_transport_mm'])
        self.assertEqual(row['psm1_count'], 6)

    def test_reach_and_success_have_distinct_denominators(self):
        def row(fault, loaded, detected, recovered, completed):
            return dict(fault=fault, initial_grip=loaded, completed=completed, recovery=recovered,
                        challenge=None if detected is None else dict(detected=detected))
        result = audit.counts([row('nominal', True, None, None, True), row('drop', False, None, None, False),
                               row('drop', True, True, True, True), row('slip', True, False, False, False)])
        self.assertEqual(result['initial_grip']['fraction'], .75)
        self.assertEqual(result['completed']['fraction'], .5)
        self.assertEqual(result['recovered_per_scheduled']['fraction'], 1/3)
        self.assertEqual(result['recovered_per_applied']['fraction'], .5)
        self.assertEqual(result['applied']['fraction'], 2/3)

    def test_zero_opportunities_does_not_imply_success(self):
        result = audit.counts([dict(fault='drop', initial_grip=False, completed=False,
                                    recovery=None, challenge=None)])
        self.assertIsNone(result['recovered_per_applied']['fraction'])
        self.assertEqual(result['recovered_per_scheduled']['fraction'], 0.)
        with self.assertRaises(ValueError):
            audit.fraction(1, 0)

    def test_wrong_slip_direction_is_rejected(self):
        _, policy = grid.settings(SPEC, 'slip_minus')
        frame = dict(step_before=285, closures=2, stage='alarm', contacts={'psm1': [{}]*4},
                     health={'psm1': dict(state='slip', drift_mm=.34)})
        d = dict(scenario='slip_minus', recovery=policy, slot=SPEC['cases']['slip_minus'],
                 events=[dict(arm='psm1')], monitor=[None]*285+[frame],
                 tracking=[None]*284+[dict(tick=30, phase='review_5')])
        tcp = np.zeros((286, 2, 3, 4))
        v = np.array([0., 1., 0.])
        tcp[-1, 0, :, 3] = -.0004*v
        self.assertTrue(audit.check_challenge(d, range(286), tcp, v)['detected'])
        tcp[-1, 0, :, 3] *= -1
        with self.assertRaisesRegex(ValueError, 'incorrect perturbation'):
            audit.check_challenge(d, range(286), tcp, v)

    def test_contact_count_alone_cannot_explain_a_rejection(self):
        d = dict(error='insufficient audited depth', phase='prepare')
        for depth in (2.50, 3.25):
            with self.assertRaisesRegex(ValueError, 'no shallow contact'):
                audit.check_refusal(None, d, {'psm1': dict(count=5, deepest_mm=depth)}, None, None, None, None)
        d.update(error='psm3 excessive slip', phase='preload')
        with self.assertRaisesRegex(ValueError, 'no transport deficit'):
            audit.check_refusal(None, d, {'psm3': dict(count=4, transport_mm=.16)}, None, None, None, None)


if __name__ == '__main__':
    unittest.main()
