"""Terminal station reserve and anti-stale return checks without a simulator."""
from copy import deepcopy
from dataclasses import make_dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis', 'vision')]
import run_phase3_closed_loop as run
from run_phase3_closed_loop import base, optics, terminal


def entry():
    reviews = {str(n)+'_review': dict(verdict='BELOW' if n else 'UNCUT', prefix=n, alternate=False)
               for n in (0, 3, 5, 7)}
    captures = {str(i): {} for i in range(18)}
    captures['019_review'] = dict(closed=True, tick=19, moves=19, alternate=False, shutter=False, sigma=0.,
                                  closures=4, ecm=[0., 4.5, .088], fov_deg=20, q=[0.]*6, sha256='primary')
    trace = [dict(state='READ', prefix=7, bites=4, tick=18)]
    moves = [dict(q=[0.]*6, accepted=True, closed=True) for _ in range(19)]
    return dict(receipts=reviews, trace=trace, captures=captures, moves=moves, entrance_q=[0.]*6)


class FinalTests(unittest.TestCase):
    def test_one_fresh_primary_required_before_and_after_logging(self):
        data = entry()
        self.assertTrue(run.fresh(data, '019_review'))
        data['receipts']['019_review'] = dict(verdict='TARGET', prefix=9, prior=7, alternate=False)
        self.assertTrue(run.fresh(data, '019_review'))
        for field, value in [('tick', 18), ('closed', False), ('moves', 18), ('alternate', True),
                             ('shutter', True), ('sigma', .0005), ('ecm', [0., 0., .088]),
                             ('fov_deg', 15), ('q', [1.]*6), ('closures', 3)]:
            bad = deepcopy(data)
            bad['captures']['019_review'][field] = value
            self.assertFalse(run.fresh(bad, '019_review'), field)
        data['moves'][-1]['accepted'] = False
        self.assertFalse(run.fresh(data, '019_review'))

    def test_skipped_progress_and_stale_images_are_rejected(self):
        data = entry()
        data['receipts']['7_review']['prefix'] = 5
        self.assertFalse(run.fresh(data, '019_review'))
        data = entry()
        data['captures']['020_work'] = {}
        self.assertFalse(run.fresh(data, '019_review'))
        data = entry()
        port = SimpleNamespace(report=data, ready_q=np.ones(6), optics=SimpleNamespace(phase='019_review'),
                               closures=4, closed=lambda: True)
        for key in (None, 'prior'):
            data['permit_sha256'] = key
            with self.assertRaisesRegex(ValueError, 'missing final primary permit'):
                run.Port.move(port, port.ready_q)

    def test_terminal_cap_only_shortens_original_motion(self):
        chart = make_dataclass('Chart', ('aim', 'limit'))(np.array([.00235, 0., 0.]), None)
        observed = chart, 'primary', np.eye(3), np.zeros(3), np.zeros(3), np.array([1., 0., 0.])
        with patch.object(terminal.align, 'observe', return_value=observed), \
                patch.object(terminal.optics.optics, 'pixel_reserve', return_value=.00003), \
                patch.object(terminal, 'original', side_effect=lambda *args: (args[4], {})):
            q, _ = terminal.plan(dict(focal=100), None, None, 7, .002, 4.75, .25)
            self.assertAlmostEqual(q, .00189)
            q, _ = terminal.plan(dict(focal=100), None, None, 7, .0017, 4.75, .25)
            self.assertEqual(q, .0017)
            q, _ = terminal.plan({}, None, None, 5, .002, 4.75, .3)
            self.assertEqual(q, .002)

    def test_terminal_grid_matches_four_rehearsals(self):
        spec = base.load(ROOT/'config/task/phase3_closed_loop_v1.json')
        plan = spec['screens']['7']
        path = ROOT/plan['summary']
        report = base.load(optics.verify(path, plan['sha256']))
        reg = base.load(optics.verify(path.with_name('registration.json'), report['registration_sha256']))
        self.assertEqual(base.sha256(Path(terminal.__file__)), reg['plan']['planner_sha256'])
        rows = report['cases']+report['feedback']
        self.assertEqual(len(rows), 4)
        joint = []
        for group in zip(*(r['candidates'] for r in rows), strict=True):
            if all(c['exact'] for c in group):
                joint.append([group[0]['angle_deg'], group[0]['fraction']])
                for c in group:
                    self.assertLessEqual(c['advance_mm'], min(c['ninth_cap_mm'], c['prior_mm'])+1e-10)
                    self.assertEqual(c['predicted']['lost'], 18)
                    self.assertEqual(c['predicted']['off_centre'], [])
        self.assertEqual(joint, report['passing'])
        self.assertEqual(len(joint), 11)
        self.assertEqual(report['selected'], [4.75, .25])

    def test_verified_series_and_contact_release(self):
        doc = base.load(ROOT/'validation/task/phase3_closed_loop_v1/summary.json')
        batch, _ = run.registration(ROOT/'config/task/phase3_closed_loop_v1.json')
        self.assertEqual(doc['registration_sha256'], optics.digest(batch))
        self.assertTrue(doc['passed'])
        self.assertEqual(doc['verified'], 4)
        self.assertEqual(len(doc['pairs']), 2)
        self.assertTrue(all(p['matched'] and p['outcome'] == 'tie' and p['triggers'] == 15 for p in doc['pairs']))
        for entry in doc['cases']:
            self.assertEqual(entry['progress'], [0, 3, 5, 7, 9])
            self.assertTrue(entry['verified'] and all(entry['gates'].values()))
            self.assertEqual(entry['off_centre'], [])
            self.assertEqual([e['newly_lost'] for e in entry['events']], [6, 4, 4, 4])
            self.assertEqual(entry['support']['steps'], 717)
            self.assertGreaterEqual(min(entry['support']['min_deep_nodes'].values()), 2)
            self.assertGreaterEqual(min(entry['support']['retained'].values()), 3)
            self.assertEqual(entry['completion']['states'], ['OPEN']*9+['INTACT']*2)
            self.assertEqual(entry['completion']['release_counts'], [dict(psm1=0, psm3=0)]*5)
            self.assertLessEqual(max(x['active_mm'] for x in entry['late']), .070)
            self.assertGreaterEqual(entry['optical_checks'], 2)

    def test_earlier_images_and_obscured_endpoints_refuse_permission(self):
        folder = ROOT/'validation/task/phase3_target_controls_v1'
        doc = base.load(folder/'summary.json')
        reg = base.load(optics.verify(folder/'registration.json', doc['registration_sha256']))
        for key, digest in reg['sources'].items():
            self.assertEqual(base.sha256(ROOT/key), digest)
        self.assertEqual(reg['summary_sha256'], base.sha256(ROOT/'validation/task/phase3_closed_loop_v1/summary.json'))
        self.assertTrue(doc['passed'])
        self.assertEqual((doc['positives'], doc['negatives']), (4, 32))
        for case in doc['cases']:
            self.assertEqual(len(case['trials']), 9)
            for trial in case['trials']:
                self.assertTrue(trial['correct'])
                self.assertEqual((trial['verdict'], trial['prefix']),
                                 ('TARGET', 9) if trial['input'] == '019_review' else ('UNKNOWN', None))


if __name__ == '__main__':
    unittest.main()
