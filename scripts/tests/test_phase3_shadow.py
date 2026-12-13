"""The shadow reader may log a decision but must never influence the original receipt."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis', 'vision')]
import run_phase3_shadow_cut as shadow
import verify_phase3_shadow_cut as audit
import verify_phase3_shadow_replay as replay
from run_phase3_shadow_cut import base, guard


def sample_port():
    port = object.__new__(shadow.ShadowPort)
    port.optics = SimpleNamespace(phase='006_review', a=SimpleNamespace(out=Path('.')))
    port.closures = 1
    port.stationary = lambda: True
    port.alt = False
    port.report = dict(captures={'006_review': {}}, receipts={})
    return port


class ShadowBoundary(unittest.TestCase):
    def test_preview_cannot_pass_with_changed_clearance_or_support(self):
        refs = base.load(shadow.PREVIEWS)
        self.assertEqual((refs['scheduled'], refs['qualified']), (5, 5))
        for record in refs['cases']:
            pin = record['support']['preload_sha256']
            self.assertTrue(guard.eligible(record, pin))
            self.assertFalse(guard.eligible(record, 'different'))
            for section, field, key, value in [
                    ('views', 'open', 'blade_deg', 5.01), ('views', 'open', 'room_mm', -.0001),
                    ('support', 'retained', 'psm1', 2), ('support', 'min_deep_nodes', 'psm3', 1)]:
                case = deepcopy(record)
                case[section][field][key] = value
                self.assertFalse(guard.eligible(case, pin))
            self.assertFalse(guard.eligible(dict(record, closures=1), pin))

    def test_five_native_controls_permit_no_fixture_in_the_shadow_batch(self):
        plan = base.load(shadow.SPEC)
        previous = base.load(shadow.PREVIEWS)
        self.assertEqual(plan['rehearsal_sha256'], base.sha256(shadow.PREVIEWS))
        self.assertEqual(plan['eligible'], [r['name'] for r in previous['cases']])
        self.assertIsNot(shadow.ShadowPort.cut, shadow.live.Port.cut)
        self.assertIs(shadow.ShadowPort.cut, shadow.cut.MatchedPort.cut)
        self.assertIs(shadow.ShadowPort.verb, shadow.live.Port.verb)
        self.assertNotIn('prepareWallControl', shadow.live.first.overlay()+shadow.live.third.renderer())

    def test_shadow_acceptance_cannot_override_original_unknown(self):
        port = sample_port()
        observation = dict(wall=dict(candidate=True))
        with patch.object(shadow, 'read_only', return_value=observation):
            with self.assertRaisesRegex(ValueError, 'first optical review refused'):
                port.log_receipt(0, 'UNKNOWN', None)
        self.assertEqual(port.report['receipts']['006_review'],
                         dict(prior=0, verdict='UNKNOWN', prefix=None, alternate=False))
        self.assertEqual(port.report['wall_observations']['006_review'], observation)

    def test_shadow_exception_cannot_change_original_stop(self):
        for verdict, prefix, expected in [('BELOW', 3, shadow.live.FirstReview),
                                          ('UNKNOWN', None, ValueError)]:
            port = sample_port()
            with patch.object(shadow, 'read_only', side_effect=RuntimeError('bad frame')):
                with self.assertRaises(expected):
                    port.log_receipt(0, verdict, prefix)
            self.assertEqual(port.report['wall_observations']['006_review'], dict(error='bad frame'))
            self.assertEqual(port.report['receipts']['006_review']['verdict'], verdict)

    def test_initial_review_does_not_turn_shadow_into_a_command(self):
        port = sample_port()
        port.optics.phase = '002_review'
        port.closures = 0
        port.report['captures'] = {'002_review': {}}
        with patch.object(shadow, 'read_only', return_value=dict(wall=dict(candidate=True))):
            self.assertIsNone(port.log_receipt(None, 'UNCUT', 0))
        self.assertEqual(port.closures, 0)
        self.assertEqual(port.report['receipts']['002_review']['prefix'], 0)

    def test_only_a_closed_return_to_the_same_entrance_counts(self):
        captures = {k: {} for k in audit.STEPS}
        captures['006_review'].update(moves=5, closures=1)
        moves = [dict(q=[i], accepted=True, closed=i != 3) for i in (1, 2, 3, 2, 1)]
        reason = 'first optical review refused'
        after = dict(prior=0, verdict='UNKNOWN', prefix=None, alternate=False)
        data = dict(captures=captures, moves=moves, closed=True, ready=False, closures=1,
                    state='FAILED', reason=reason, q=[1], entrance_q=[1],
                    receipts={'002_review': {}, '006_review': after})
        result = dict(passed=False, outcome='rejected', error=reason)
        self.assertTrue(audit.stopped(data, result))
        self.assertFalse(audit.first.stopped_at_receipt(data))
        for change in (dict(ready=True), dict(closures=2), dict(q=[2]), dict(reason='other stop')):
            self.assertFalse(audit.stopped(dict(data, **change), result))
        after['alternate'] = True
        self.assertFalse(audit.stopped(data, result))
        after['alternate'] = False
        moves[3]['q'] = [1]
        self.assertFalse(audit.stopped(data, result))

    def test_refused_rehearsals_remain_in_denominator(self):
        missing = dict(shadow_passed=False, original_verified=False)
        false = dict(first=dict(closures=1), original_verified=False, shadow_passed=False,
                     observations={'006_review': dict(wall=dict(candidate=True), exact=False, ablations={})})
        report = audit.totals([missing]*4+[false])
        self.assertEqual((report['scheduled'], report['executed'], report['false_accepts']), (5, 1, 1))
        self.assertFalse(report['shadow_passed'])


class ShadowAudit(unittest.TestCase):
    def test_frozen_replay_is_bound_to_the_same_five_slots(self):
        doc = base.load(ROOT/'validation/task/phase3_shadow_cut_v1/summary.json')
        plan = base.load(replay.SPEC)
        self.assertEqual(doc['registration_sha256'], plan['batch_sha256'])
        self.assertEqual(base.sha256(Path(audit.__file__)), plan['verifier_sha256'])
        self.assertEqual(doc['replay']['spec_sha256'], base.sha256(replay.SPEC))
        self.assertEqual(doc['replay']['source_sha256'], base.sha256(Path(replay.__file__)))
        refs = base.load(shadow.PREVIEWS)
        for source in (doc, refs):
            for name, pin in source['sources'].items():
                self.assertEqual(base.sha256(ROOT/name), pin)
        self.assertEqual([r['name'] for r in doc['cases']], [r['name'] for r in refs['cases']])
        for key, value in audit.totals(doc['cases']).items():
            self.assertEqual(value, doc[key])
        self.assertEqual(doc['reviewed'], doc['replay']['compared'])
        self.assertEqual((doc['scheduled'], doc['executed'], doc['reviewed']), (5, 5, 10))
        self.assertEqual((doc['true_accepts'], doc['false_accepts'], doc['ablations_refused']), (5, 0, 15))
        self.assertEqual((doc['original_verified'], doc['shadow_verified']), (0, 5))
        self.assertFalse(doc['controller_authorized'])

    def test_all_observations_are_independent_of_the_primary_stop(self):
        doc = base.load(ROOT/'validation/task/phase3_shadow_cut_v1/summary.json')
        for case in doc['cases']:
            first = case['first']
            self.assertTrue(all(case['gates'].values()))
            self.assertTrue(first['gates']['native_replay'] and first['gates']['six_only'])
            self.assertEqual(case['status'], 'rejected')
            self.assertEqual(first['progress'], [0, None])
            self.assertFalse(first['gates']['primary'] or first['verified'])
            self.assertEqual(first['final']['newly_dead_edges'], 6)
            self.assertEqual(first['support']['steps'], 294)
            self.assertGreaterEqual(min(first['support']['min_deep_nodes'].values()), 2)
            self.assertGreaterEqual(min(first['support']['min_deepest_mm'].values()), 2.5)
            before, after = [case['observations'][k] for k in ('002_review', '006_review')]
            self.assertEqual(before['wall']['states'], ['INTACT']*5)
            self.assertFalse(before['wall']['candidate'])
            self.assertEqual(after['wall']['states'], ['OPEN']*3+['INTACT']*2)
            self.assertTrue(after['wall']['candidate'])
            self.assertEqual(after['original']['verdict'], 'UNKNOWN')
            self.assertEqual(after['wall']['rows'][2]['deep_px'], 0)
            self.assertEqual(len(after['ablations']), 3)
            self.assertTrue(all(not a['candidate'] and a['states'][2] == 'UNKNOWN'
                                for a in after['ablations'].values()))

    def test_json_adapter_changes_only_pair_representation(self):
        pair = (dict(error=.125), dict(error=.0625))
        raw = dict(rows=[dict(inward=pair, status='OPEN')], candidate=True)
        stored = replay.archive_form(raw)
        self.assertIsInstance(raw['rows'][0]['inward'], tuple)
        self.assertIsInstance(stored['rows'][0]['inward'], list)
        self.assertEqual(replay.encoded(raw), replay.encoded(stored))
        changed = deepcopy(stored)
        changed['rows'][0]['inward'][1]['error'] += 1e-14
        self.assertNotEqual(replay.encoded(raw), replay.encoded(changed))
        with self.assertRaises(ValueError):
            replay.archive_form(dict(rows=[dict(inward=pair[:1])]))
        with self.assertRaises(ValueError):
            replay.archive_form(dict(rows=[dict(inward=pair, error=float('nan'))]))


if __name__ == '__main__':
    unittest.main()
