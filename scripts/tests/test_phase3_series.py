"""Fail-closed progress, damage and second-bite development evidence."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis', 'vision')]
import verify_phase3_series as verify
from verify_phase3_series import base, blade, five, optics, run, wall


class SeriesTests(unittest.TestCase):
    def test_only_supported_progress_can_authorize_target(self):
        image = SimpleNamespace(rgb=None, depth=None, far=.4)
        with patch.object(five, 'evaluate', return_value={'candidate': True}) as reader:
            for prior in (2, 5., True, 9, -1):
                self.assertEqual(five.receipt(image, prior, 0), five.gate.REFUSED)
            self.assertEqual(five.receipt(image, 7, .0005), five.gate.REFUSED)
            reader.assert_not_called()
            for prior, wanted in ((3, ('BELOW', 5)), (5, ('BELOW', 7)), (7, ('TARGET', 9))):
                self.assertEqual(five.receipt(image, prior, 0), wanted)
                reader.assert_called_with(None, None, .4, prior+2)
            reader.return_value = {'candidate': False}
            self.assertEqual(five.receipt(image, 7, 0), five.gate.REFUSED)
            reader.side_effect = ValueError('no printed banks')
            self.assertEqual(five.receipt(image, 7, 0), five.gate.REFUSED)

    def test_open_budget_stops_before_any_command(self):
        for n, reason in ((2, five.STOP), (3, run.STOP), (4, run.STOP)):
            port = SimpleNamespace(closures=n, study={'closures': n})
            with self.assertRaisesRegex(ValueError, reason):
                run.Port.cut(port)

    def test_no_partial_or_extra_damage_passes(self):
        table = np.array([[11+24*j, 11+24*j+d, int(j >= 9)] for j in range(10) for d in (1, 25)])
        self.assertTrue(blade.exact(table, 9))
        for k in range(len(table)):
            broken = table.copy()
            broken[k, 2] = 1-broken[k, 2]
            self.assertFalse(blade.exact(broken, 9))
        self.assertFalse(blade.exact(np.vstack([table, [10, 11, 0]]), 9))

    def test_transverse_requires_real_contiguous_depth(self):
        shape = (16, 24)
        z = np.full(shape, .124)
        owner = np.zeros(shape, int)
        owner[8:] = 1
        anchors = [[np.zeros(shape, bool) for _ in (0, 1)] for _ in range(2)]
        anchors[0][0][:8, :5] = anchors[1][0][:8, 19:] = True
        rim = (np.indices(shape)[1] >= 5) & (np.indices(shape)[1] < 19)
        z[rim] = .125
        z[0:2, 5:19] = .150
        rim[0:2] = False
        bank = np.full(shape, -1)
        bank[anchors[0][0]], bank[anchors[1][0]] = 0, 13
        blank = np.full(shape, -1)
        def local(depth, banks, own, j):
            return (np.full(shape, .124+.0005*j), 0.), ()
        def read():
            return wall.transverse(0, z, np.ones(shape, bool), bank, blank, blank, anchors, owner,
                                   rim, rim & (owner == 1)).any()
        with patch.object(wall.split, 'local', local):
            self.assertTrue(read())
            z[8:] += .00015
            self.assertFalse(read())
            z[8:] -= .00015
            z[:2, 5:19] = .124
            self.assertFalse(read())

    def test_failed_screens_and_partial_cut_are_preserved(self):
        def read(name):
            return base.load(ROOT/'validation/task'/name/'summary.json')
        self.assertEqual(read('phase3_second_preview_v1')['qualified'], 0)
        self.assertEqual(read('phase3_five_rows_v1')['confirmed'], 0)
        self.assertIsNone(read('phase3_depth_bridge_v1')['selected'])
        self.assertTrue(read('phase3_transverse_wall_v1')['passed'])
        v2 = read('phase3_five_rows_v2')
        self.assertEqual(v2['confirmed'], 1)
        self.assertEqual(v2['cases'][1]['events'][1]['fk_disagreement'], [[107, 132]])
        self.assertEqual(v2['cases'][1]['states'][4], 'PARTIAL')
        self.assertEqual(read('phase3_reserve_second_v1')['passing'], [[4.75, .25]])
        self.assertEqual(read('phase3_series_five_v1')['confirmed'], 1)
        tests = read('phase3_wall_path_v1')
        self.assertTrue(tests['passed'])
        self.assertEqual(sum(x['accepted'] for x in tests['trials']), 3)
        self.assertEqual(sum(len(x['refusals']) for x in tests['trials']), 8)
        self.assertTrue(all(x['expected'] == x['accepted'] and all(x['refusals'].values())
                            for x in tests['trials']))

    def test_stale_or_ambiguous_last_receipt_cannot_pass(self):
        for alt, still, closed, verdict in ((True, True, True, 'TARGET'), (False, False, True, 'TARGET'),
                                             (False, True, False, 'TARGET'), (False, True, True, 'UNKNOWN')):
            port = SimpleNamespace(closures=4, study={'closures': 4}, optics=SimpleNamespace(phase='last'),
                                   report={'receipts': {}}, alt=alt, stationary=lambda: still, closed=lambda: closed)
            with self.assertRaisesRegex(ValueError, 'continuous optical review refused'):
                run.Port.log_receipt(port, 7, verdict, 9)

    def test_ready_release_requires_five_zero_contact_samples(self):
        state = {'prefix_rows': 9, 'newly_dead_edges': 18}
        edges = [[11+24*j, 11+24*j+d, 0] for j in range(9) for d in (1, 25)]
        marks = {k: dict(t=i, edges=state, closures=4, stats=dict(torn=0, cut_events=[]),
                         counts=dict(psm1=0, psm3=0)) for i, k in enumerate(
                             ['ready']+['release_'+str(i) for i in range(5)])}
        result = dict(checkpoints=marks, tissue=dict(cut_events=[]))
        self.assertTrue(verify.release(None, result, state, edges))
        marks['release_3']['counts']['psm1'] = 1
        with self.assertRaisesRegex(ValueError, 'residual contact'):
            verify.release(None, result, state, edges)
        del marks['release_3']
        self.assertFalse(verify.release(None, result, state, edges))

    def test_independent_rehearsal_and_reserve_bindings(self):
        for name in ('phase3_series_alignment_v1', 'phase3_depth_bridge_v1', 'phase3_transverse_wall_v1',
                     'phase3_reserve_second_v1', 'phase3_wall_path_v1'):
            root = ROOT/'validation/task'/name
            result = base.load(root/'summary.json')
            registration = base.load(optics.verify(root/'registration.json', result['registration_sha256']))
            for key, pin in registration['sources'].items():
                self.assertEqual(base.sha256(ROOT/key), pin, key)

    def test_two_fresh_five_row_readings_and_inhibited_third(self):
        import run_phase3_series_v2 as path_run
        batch, _ = path_run.registration(ROOT/'config/task/phase3_series_five_v2.json')
        doc = base.load(ROOT/'validation/task/phase3_series_five_v2/summary.json')
        self.assertEqual(doc['registration_sha256'], optics.digest(batch))
        self.assertEqual((doc['confirmed'], doc['verified']), (2, 0))
        for case in doc['cases']:
            self.assertEqual(case['progress'], [0, 3, 5])
            self.assertEqual(case['reason'], five.STOP)
            self.assertEqual(case['final']['newly_dead_edges'], 10)
            self.assertTrue(all(item['exact'] for item in case['events']))
            self.assertEqual(case['off_centre'], [])
            self.assertFalse(case['gates']['withdrawal'])
            self.assertEqual(len(case['predicted']['off_centre']), 23)
        for name in ('phase3_second_preview_v1', 'phase3_five_rows_v1', 'phase3_five_rows_v2',
                     'phase3_series_five_v1'):
            doc = base.load(ROOT/'validation/task'/name/'summary.json')
            for key, pin in doc['sources'].items():
                self.assertEqual(base.sha256(ROOT/key), pin, key)


if __name__ == '__main__':
    unittest.main()
