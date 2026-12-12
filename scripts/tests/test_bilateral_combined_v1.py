"""Deterministic offline checks for the prospective combined-grip screen."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_combined_v1 as run
import verify_bilateral_combined_v1 as audit

BATCH = run.manifest()
REFERENCE = run.base.load(run.PARENT)


def filled():
    prior = {r['name']:r['support_sha256'] for r in REFERENCE['cases']}
    results = []
    for name, slot in BATCH['cases'].items():
        grip, _ = run.settings(BATCH, name)
        disturbed = slot['fault'] != 'nominal'
        results.append(dict(name=name, fault=slot['fault'], control=name in prior,
                            layer_mm=1000*grip['layer_m'], friction=grip['friction'],
                            depth_mm=grip['arms']['psm1']['depth_mm'], offset_v_mm=slot.get('offset_v_mm'),
                            initial_grip=True, completed=True, released=True, physical_recovery=dict(retained=3),
                            challenge=dict(detected=True, alarm=slot['fault']) if disturbed else None,
                            recovery=dict(retained=3) if disturbed else None, support_sha256=prior.get(name),
                            prefix=dict(steps=285, sha256='matched')))
    return results


class RegisteredScreen(unittest.TestCase):
    def test_unique_cross_and_frozen_policy(self):
        levels = BATCH['study']['levels']
        expected = set(product(*(levels[k] for k in run.FACTORS)))
        actual = []
        for row in filled():
            if not row['control']:
                actual.append(tuple(row[k] for k in run.FACTORS))
        self.assertEqual(len(actual), 16)
        self.assertEqual(set(actual), expected)
        old = run.previous.slot_batch(run.previous.manifest('half_both'), 'nominal')
        self.assertEqual(BATCH['adaptation'], old['adaptation'])
        self.assertEqual(BATCH['adaptation']['probe_retries'], 1)

    def test_fixture_only_changes_registered_inputs(self):
        for name, slot in BATCH['cases'].items():
            self.assertEqual(run.settings(BATCH, name), audit.expected_settings(name, slot))
            grip, recovery = run.settings(BATCH, name)
            self.assertEqual(recovery['injection_after_step'], 285)
            self.assertEqual(recovery['attempts'], 1)
            self.assertEqual(recovery['stable_steps'], 30)
            self.assertEqual(grip['arms']['psm3']['depth_mm'], 2.6)
            if name not in BATCH['study']['controls']:
                self.assertEqual(recovery['scenarios'][name],
                                 dict(arm='psm1', expected='slip', offset_v_mm=slot['offset_v_mm']))

    def test_rejects_missing_or_out_of_plan_levels(self):
        for factor, values in [('friction', [.4, .4]), ('depth_mm', [2.5]), ('offset_v_mm', [.3, -.3]),
                               ('layer_mm', [.5, .75])]:
            spec = deepcopy(BATCH['study'])
            spec['levels'][factor] = values
            with self.assertRaises(ValueError):
                run.make_cases(spec, BATCH['cases'])

    def test_independent_initialization(self):
        n = 't50_f40_d250_minus'
        grip, recovery = run.settings(BATCH, n)
        grip['arms']['psm1']['depth_mm'] = 3.2
        recovery['scenarios'][n]['offset_v_mm'] = .4
        self.assertEqual(run.settings(BATCH, n), audit.expected_settings(n, BATCH['cases'][n]))

    def test_parent_input_drift_prevents_collection(self):
        from unittest.mock import patch
        changed = deepcopy(BATCH['parent'])
        changed['study']['treatments']['half_both']['tighten_rad'] = .005
        with patch.object(run.previous, 'manifest', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'frozen trial'):
                run.manifest()


class PairedScoring(unittest.TestCase):
    def test_controls_are_not_extra_successes(self):
        summary = audit.summarize(filled(), REFERENCE)
        self.assertTrue(summary['comparison']['target_met'])
        self.assertEqual(summary['counts']['completed']['total'], 16)
        self.assertEqual(summary['controls']['applied']['total'], 3)
        self.assertEqual(len(summary['pairs']), 8)
        for group in summary['by_factor'].values():
            self.assertEqual([v['completed']['total'] for v in group.values()], [8, 8])

    def test_control_hash_mismatch_blocks_target(self):
        rows = filled()
        rows[0]['support_sha256'] = 'different'
        s = audit.summarize(rows, REFERENCE)
        self.assertEqual(s['comparison']['controls_reproduced'], 3)
        self.assertFalse(s['comparison']['target_met'])

    def test_unreached_pair_stays_in_scheduled_denominators(self):
        rows = filled()
        for row in rows[-2:]:
            row.update(initial_grip=False, challenge=None, recovery=None, physical_recovery=None, released=False,
                       completed=False, failed_gate='transport',
                       rejection='low transfer', prefix=dict(steps=128, sha256='matched'))
        s = audit.summarize(rows, REFERENCE)
        self.assertEqual(s['counts']['recovered_per_applied'], audit.grid.fraction(14, 14))
        self.assertEqual(s['counts']['recovered_per_scheduled'], audit.grid.fraction(14, 16))
        self.assertEqual(s['comparison']['pairs_challenged'], 7)
        self.assertFalse(s['comparison']['target_met'])

    def test_stop_after_recovery_is_not_a_completion(self):
        rows = filled()
        rows[-1].update(completed=False, released=False, failed_gate='aim', rejection='stale target at closure')
        s = audit.summarize(rows, REFERENCE)
        self.assertEqual(s['counts']['recovered_per_scheduled']['successes'], 16)
        self.assertEqual(s['counts']['completed']['successes'], 15)
        self.assertEqual(s['comparison']['pairs_both_completed'], 7)
        self.assertFalse(s['comparison']['target_met'])

    def test_invalid_prefix_or_direction_fails_closed(self):
        for change in [dict(prefix=dict(steps=284, sha256='matched')), dict(offset_v_mm=.4),
                       dict(prefix=dict(steps=285, sha256='changed')), dict(challenge=None)]:
            rows = filled()
            rows[-1].update(change)
            with self.assertRaises(ValueError):
                audit.summarize(rows, REFERENCE)
        with self.assertRaises(ValueError):
            audit.compare_pairs(filled()[4:-1])

    def test_weak_alarm_does_not_earn_a_protocol_success(self):
        rows = filled()
        rows[-1].update(challenge=dict(detected=False, alarm='weak'), completed=False, recovery=None,
                        failed_gate='alarm_class')
        s = audit.summarize(rows, REFERENCE)
        self.assertEqual(s['physical']['released']['successes'], 16)
        self.assertEqual(s['physical']['recovered']['successes'], 16)
        self.assertEqual(s['counts']['detected']['successes'], 15)
        self.assertEqual(s['counts']['recovered_per_applied']['successes'], 15)
        self.assertFalse(s['comparison']['target_met'])
        rows[-1]['recovery'] = dict(retained=3)
        with self.assertRaisesRegex(ValueError, 'strict recovery'):
            audit.summarize(rows, REFERENCE)

    def test_first_and_terminal_failures_can_differ(self):
        rows = filled()
        rows[-1].update(challenge=dict(detected=False, alarm='weak'), completed=False, released=False,
                        recovery=None, failed_gate='second_loss')
        s = audit.summarize(rows, REFERENCE)
        self.assertEqual(s['comparison']['first_failures'], {'alarm_class': 1})
        self.assertEqual(s['comparison']['failures_by_gate'], {'second_loss': 1})

    def test_losing_only_deep_node_is_visible_even_with_three_others(self):
        nodes = np.zeros((4, 14, 24, 3))
        nodes[:, :, :, 1] = np.arange(14)[:, None]*.001
        nodes[:, 1, 1:5, 0] = [.0005, .001, .0015, .0025]
        frames = [dict(contacts=dict(psm1=[dict(node=i) for i in ids]))
                  for ids in ([25, 26, 27, 28], [], [25, 26, 27, 28], [25, 26, 27])]
        d = dict(events=[dict(start=1, arm='psm1', reclosed=2)], monitor=frames)
        trace = audit.depth_trace(d, nodes, np.eye(3)[0], np.eye(3)[1])
        self.assertEqual(trace['reclosed']['deep'], [28])
        self.assertEqual(trace['first_reload']['deep'], [])
        self.assertAlmostEqual(trace['first_reload']['deepest_mm'], 1.5)
        self.assertEqual(trace['alarm']['deepest_mm'], 0.)

    def test_fingerprint_includes_setup_and_excludes_injected_frame(self):
        with tempfile.TemporaryDirectory() as location:
            folder = Path(location)
            nodes, tcp = np.zeros((286, 3)), np.zeros((286, 2))
            def f():
                return audit.prefix(folder, {}, nodes, tcp)
            reference = f()
            nodes[285, 0] = 1.
            self.assertEqual(f(), reference)
            tcp[284, 1] = 1.
            self.assertNotEqual(f(), reference)
            tcp[284, 1] = 0.
            self.assertNotEqual(audit.prefix(folder, {'setup_sha256': 'changed'}, nodes, tcp), reference)
            (folder/'psm1_entry.npz').write_bytes(b'changed mesh')
            self.assertNotEqual(f(), reference)


if __name__ == '__main__':
    unittest.main()
