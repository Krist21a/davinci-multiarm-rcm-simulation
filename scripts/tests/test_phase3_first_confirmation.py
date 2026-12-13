"""The primary wall decision can terminate a first bite, never continue it."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis', 'vision')]
import verify_phase3_first_confirmation as audit
import verify_phase3_confirmation_replay as paired_replay
from verify_phase3_first_confirmation import base, gate, optics, replay, run

SUMMARY = replay.ARCHIVE/'phase3_first_confirmation_v1/summary.json'


class PrimaryBoundary(unittest.TestCase):
    def test_install_is_scoped_even_if_aborted(self):
        original = gate.live.Port
        with self.assertRaisesRegex(RuntimeError, 'abort'):
            with gate.installed():
                self.assertIs(gate.controller.receipt, gate.receipt)
                self.assertIs(gate.live.Port, gate.FirstPort)
                raise RuntimeError('abort')
        self.assertIs(gate.controller.receipt, gate.original)
        self.assertIs(gate.live.Port, original)

    def test_only_first_primary_progress_is_eligible(self):
        frame = SimpleNamespace(rgb=object(), depth=object(), far=1.)
        with patch.object(gate, 'original', return_value=('UNCUT', 0)) as prior, \
                patch.object(gate, 'read', return_value=gate.CONFIRMED) as read:
            self.assertEqual(gate.receipt(frame, None, 0.), ('UNCUT', 0))
            prior.assert_called_once_with(frame, None, 0.)
            for prefix, noise in ((False, 0), (0., 0), (3, 0), (0, .0005), (-1, 0)):
                self.assertEqual(gate.receipt(frame, prefix, noise), gate.REFUSED)
            read.assert_not_called()
            self.assertEqual(gate.receipt(frame, 0, 0.), gate.CONFIRMED)
            read.assert_called_once_with(frame.rgb, frame.depth, frame.far)

    def test_discontinuous_or_damaged_five_rows_are_never_accepted(self):
        rgb = np.broadcast_to(np.uint8(1), (1920, 2560, 3))
        z = np.broadcast_to(np.float32(.12), (1920, 2560))
        correct = dict(states=['OPEN']*3+['INTACT']*2, continuous=True, candidate=True)
        with patch.object(gate.native, 'classify') as reader:
            for key in ('continuous', 'candidate'):
                reader.return_value = dict(correct, **{key: False}), {}
                self.assertEqual(gate.read(rgb, z, 1.), gate.REFUSED)
            for i, state in [(2, 'PARTIAL'), (3, 'PARTIAL'), (4, 'UNKNOWN'), (1, 'INTACT')]:
                invalid = deepcopy(correct)
                invalid['states'][i] = state
                reader.return_value = invalid, {}
                self.assertEqual(gate.read(rgb, z, 1.), gate.REFUSED)
            reader.return_value = correct, {}
            self.assertEqual(gate.read(rgb, z, 1.), gate.CONFIRMED)
            self.assertEqual(gate.read(rgb, z[:-1], 1.), gate.REFUSED)
            self.assertEqual(gate.read(rgb, z, float('nan')), gate.REFUSED)

    def test_expected_sensor_refusals_stop_instead_of_retry(self):
        f = SimpleNamespace(rgb=None, depth=None, far=1.)
        with patch.object(gate, 'read', side_effect=ValueError('missing printed bank')):
            self.assertFalse(replay.terminal(f, 'hash'))
        with patch.object(gate, 'read', side_effect=RuntimeError('camera disconnected')):
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                replay.terminal(f, 'hash')
        self.assertIs(gate.controller.receipt, gate.original)

    def test_stale_or_off_pose_receipt_is_refused_before_confirmation(self):
        for key, value in (('tick', 5), ('closures', 0), ('closed', False), ('alternate', True),
                           ('moves', 4), ('ecm', [0, 0, .088]), ('q', [1.]*6),
                           ('fov_deg', 19.), ('shutter', True), ('sigma', .0005)):
            port = replay.stationary_port('frame')
            port.report['captures']['006_review'][key] = value
            with self.assertRaisesRegex(ValueError, 'invalid first return'):
                port.log_receipt(0, *gate.CONFIRMED)
            self.assertNotIn('first_review', port.report)
        for mutation in ('stale', 'previous', 'motion', 'alignment'):
            port = replay.stationary_port('frame')
            if mutation == 'stale':
                port.report['trace'][-1]['bites'] = 0
            elif mutation == 'previous':
                port.report['receipts']['002_review']['verdict'] = 'UNKNOWN'
            elif mutation == 'motion':
                port.stationary = lambda: False
            else:
                port.report['moves'][3]['q'] = [1.]*6
            with self.assertRaisesRegex(ValueError, 'invalid first return'):
                port.log_receipt(0, *gate.CONFIRMED)

    def test_both_terminal_branches_block_any_further_motion(self):
        for decision, expected in ((gate.CONFIRMED, gate.live.FirstReview), (gate.REFUSED, ValueError)):
            port = replay.stationary_port('image')
            port.w = Mock()
            with self.assertRaises(expected):
                port.log_receipt(0, *decision)
            self.assertEqual(port.report['first_review'], dict(frame_sha256='image', verdict=decision[0],
                                                               prefix=decision[1], command_permitted=False))
            with self.assertRaises(ValueError):
                port.log_receipt(0, *gate.CONFIRMED)
            with self.assertRaises(ValueError):
                port.move([0.]*6)
            with self.assertRaises(ValueError):
                port.verb(.5)
            port.w.tool_command.assert_not_called()

    def test_original_guard_and_rehearsal_are_still_in_force(self):
        self.assertIs(gate.FirstPort.cut, gate.cut.MatchedPort.cut)
        self.assertIs(gate.FirstPort.verb, gate.live.Port.verb)
        self.assertIs(run.TipPort.log_receipt, gate.FirstPort.log_receipt)
        self.assertIs(run.TipPort.move, gate.FirstPort.move)
        self.assertNotIn('prepareWallControl', gate.live.first.overlay()+gate.live.third.renderer())

    def test_replay_binding_and_failure_accounting(self):
        plan = replay.registration()
        doc = base.load(run.REPLAY)
        self.assertEqual(base.sha256(run.REPLAY), base.load(run.SPEC)['replay_sha256'])
        self.assertTrue(run.qualified(doc, plan))
        self.assertEqual(replay.totals(doc['cases']),
                         dict(scheduled=85, confirmed=15, refused=70, failed=0, passed=True))
        blocked = [r for r in doc['cases'] if r['view'] in ('tip', 'across')]
        self.assertEqual(len(blocked), 45)
        self.assertFalse(any(r['confirmed'] for r in blocked))
        for change in (dict(sha256='different'), dict(confirmed=True), dict(passed=False)):
            invalid = deepcopy(doc)
            invalid['cases'][0].update(change)
            self.assertFalse(run.qualified(invalid, plan))
        invalid = deepcopy(doc)
        invalid['cases'].pop()
        self.assertFalse(run.qualified(invalid, plan))

    def test_rejected_run_only_counts_for_the_correct_reason(self):
        port = replay.stationary_port('image')
        with self.assertRaisesRegex(ValueError, 'first optical review refused'):
            port.log_receipt(0, *gate.REFUSED)
        stop = 'first optical review refused'
        data = dict(port.report, closed=True, ready=False, closures=1, state='FAILED', reason=stop,
                    q=[0.]*6, tip_exposure=dict(tick=6, stamp=1.))
        result = dict(outcome='rejected', passed=False, error=stop)
        self.assertTrue(audit.terminal(data, result, 'tip'))
        self.assertFalse(audit.terminal(data, result, 'clear'))
        for mutation in (dict(ready=True), dict(q=[1.]*6), dict(closures=2),
                         dict(first_review=dict(data['first_review'], command_permitted=True)),
                         dict(first_review=dict(data['first_review'], frame_sha256='stale'))):
            self.assertFalse(audit.terminal(dict(data, **mutation), result, 'tip'))
        for mutation in (dict(outcome='infrastructure_error'), dict(error='grip loss'), dict(passed=True)):
            self.assertFalse(audit.terminal(data, dict(result, **mutation), 'tip'))

    def test_tip_installation_is_limited_to_the_first_return(self):
        port = object.__new__(run.TipPort)
        port.closures = 0
        with patch.object(gate.FirstPort, 'capture', return_value='unchanged') as capture:
            self.assertEqual(port.capture(True), 'unchanged')
            port.closures = 1
            self.assertEqual(port.capture(False), 'unchanged')
            port.optics = SimpleNamespace(tick=4)
            with self.assertRaisesRegex(ValueError, 'invalid tip challenge'):
                port.capture(True)
            self.assertEqual(capture.call_count, 2)


class ArchivedPairing(unittest.TestCase):
    def test_pair_reader_exposes_only_registered_paths(self):
        root = paired_replay.BatchRoot(Path('experiment'))
        for k in ('clear', 'tip'):
            self.assertEqual(root[k], root/k)
        with self.assertRaises(KeyError):
            _ = root['../other']
        plan = paired_replay.registration()
        doc = base.load(SUMMARY)
        self.assertEqual(plan, doc['replay'])
        self.assertEqual(plan['registration_sha256'], doc['registration_sha256'])
        self.assertEqual(plan['verifier_sha256'], base.sha256(Path(audit.__file__)))

    def test_complete_registered_pairs(self):
        doc, spec = base.load(SUMMARY), base.load(run.SPEC)
        self.assertEqual(doc['protocol'], spec)
        self.assertFalse(doc['further_motion_authorized'])
        self.assertEqual(doc['id'], spec['id'])
        self.assertEqual([r['name'] for r in doc['cases']], spec['preparations'])
        for path, pin in doc['sources'].items():
            self.assertEqual(base.sha256(ROOT/path), pin)
        for key, value in audit.totals(doc['cases']).items():
            self.assertEqual(doc[key], value)
        self.assertEqual((doc['scheduled'], doc['verified_clear'], doc['verified_refusals'],
                          doc['matched'], doc['passed_pairs']), (10, 5, 5, 5, 5))

    def test_same_physics_different_primary_receipts(self):
        rows = base.load(SUMMARY)['cases']
        shadow = base.load(replay.SHADOW)['cases']
        for row, old in zip(rows, shadow, strict=True):
            a, b = row['clear'], row['tip']
            self.assertEqual(row['name'], old['name'])
            self.assertTrue(row['paired'] and row['passed'])
            for key in ('support_sha256', 'moves_sha256', 'final_sha256', 'pose_sha256', 'stamp'):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a['frame_sha256'], old['observations']['006_review']['frame_sha256'])
            self.assertNotEqual(a['frame_sha256'], b['frame_sha256'])
            self.assertEqual(a['states'], ['OPEN']*3+['INTACT']*2)
            self.assertEqual(a['reference'], ['UNKNOWN', None])
            self.assertEqual(a['first']['progress'], [0, 3])
            self.assertEqual(b['first']['progress'], [0, None])
            self.assertEqual((a['outcome'], b['outcome']), ('completed', 'rejected'))
            self.assertEqual(b['first']['reason'], 'first optical review refused')
            self.assertTrue(a['first']['verified'])
            self.assertFalse(b['first']['verified'])
            vis = row['visibility']
            self.assertTrue(vis['partial'] and .10 <= vis['fraction'] <= .90)
            self.assertGreater(min(vis['core_px'], vis['visible_core_px']), 0)
            for case in (a, b):
                self.assertFalse(case['receipt']['command_permitted'])
                self.assertEqual(case['receipt']['frame_sha256'], case['frame_sha256'])
                self.assertTrue(all(case['checks'].values()))
                self.assertEqual(case['first']['closures'], 1)
                self.assertEqual(case['first']['final']['newly_dead_edges'], 6)
                self.assertTrue(case['first']['gates']['native_replay'])
                self.assertEqual(case['first']['support']['steps'], 294)
                self.assertGreaterEqual(min(case['first']['support']['min_deep_nodes'].values()), 2)


if __name__ == '__main__':
    unittest.main()
