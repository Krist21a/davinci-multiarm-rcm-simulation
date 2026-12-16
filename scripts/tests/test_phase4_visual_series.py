"""No unmarked stroke can pass on a target alone or promote a static projection to a command."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_visual_series as first
import phase4_visual_restage as stage
import phase4_visual_transfer as transfer
import phase4_visual_projection as bounded
from phase4_visual_series import read,sha


class Projection(unittest.TestCase):
    def test_segment_geometry_and_travel(self):
        u,v,w = np.eye(3)
        for cap in (.002,.003):
            for extra in (-.0001,.0002,.00045):
                ideal = -.001*v
                ray = .08*u+.1*w+v
                ray /= np.linalg.norm(ray)
                end = ideal+(cap+extra)*ray
                a,b,loss = bounded.segment(np.zeros(3),v,end,cap)
                self.assertLessEqual(np.linalg.norm(a-ideal),.00035+1.e-12)
                self.assertLessEqual(np.linalg.norm(b-a),cap-2.e-6+1.e-12)
                self.assertAlmostEqual(float(1000.*np.linalg.norm(b-end)),loss,places=10)
                self.assertAlmostEqual(np.linalg.norm(np.cross(b-a,ray)),0.)
                self.assertLessEqual((b-end)@v,1.e-12)
                self.assertEqual(loss>.00001,extra>.00035)
                if extra<0.:
                    np.testing.assert_allclose(a,ideal)

    def test_no_reverse_extension_or_fallback(self):
        u,v,w = np.eye(3)
        for axis,goal,cap in ((v,-.002*v,.002),(v,.00155*v,.002),(v,.003*v,.003),
                              (v,.0022*u,.002),(v,.001*v,.004),(2.*v,.001*v,.002),
                              (v,np.nan*u,.003)):
            with self.assertRaises(ValueError):
                bounded.segment(np.zeros(3),axis,goal,cap)

    def test_archive_integrity_and_counts(self):
        for study in (first,stage,transfer,bounded):
            root = ROOT/'validation/task'/study.ID
            start,lock,grades,summary = [read(root/(key+'.json'))
                                         for key in ('start','lock','scores','summary')]
            self.assertEqual(start['id'],study.ID)
            self.assertEqual(lock['start'],sha(root/'start.json'))
            self.assertEqual(summary['lock'],sha(root/'lock.json'))
            self.assertEqual(summary['scores'],sha(root/'scores.json'))
            self.assertTrue(all(sha(ROOT/k)==v for k,v in start['sources'].items()))
            self.assertFalse(summary['online'] or summary['authority'] or summary['new_families'])
            computed = study.summarize(grades)
            self.assertEqual({k:summary[k] for k in computed},computed)
            if study in (first,stage):
                grades['probe_0_0'].pop()
            else:
                grades['off_axis'].pop('view_7')
            with self.assertRaises(ValueError):
                study.summarize(grades)

    def test_original_failures_remain_in_evidence(self):
        def report(study):
            return read(ROOT/'validation/task'/study.ID/'summary.json')
        self.assertEqual(report(first)['total']['passed'],14)
        a = report(stage)
        self.assertEqual(a['matched'],32)
        self.assertEqual(a['replayed'],32)
        self.assertEqual(a['eligible'],[])
        self.assertEqual([row['total']['passed'] for row in a['comparison'].values()],[14,24,22,24])
        b = report(transfer)
        self.assertFalse(b['passed'])
        self.assertEqual(b['groups']['off_axis']['exact'],32)
        self.assertEqual(b['groups']['off_axis']['passed'],30)
        self.assertEqual(b['groups']['fixed']['passed'],32)

    def test_exact_structures_and_different_starting_cases(self):
        folder = ROOT/'validation/task'/bounded.ID
        grades = read(folder/'scores.json')
        self.assertTrue(bounded.summarize(grades)['passed'])
        pulled = []
        for group,cases in grades.items():
            for name,rows in cases.items():
                for i,row in enumerate(rows):
                    target = first.TARGETS[i]
                    losses = sorted([11+24*j,11+24*j+d] for j in range(target) for d in (1,25))
                    self.assertEqual(row['losses'],losses)
                    self.assertTrue(row['oriented'] and row['start_ok'] and row['passed'] and row['replayed'])
                    self.assertLessEqual(row['travel_mm'],2. if i else 3.)
                    self.assertLessEqual(row['ms'],200.)
                    self.assertLessEqual(row['tip_mm'],.40)
                    self.assertGreater(row['room_mm'],0.)
                    self.assertEqual(row['off_centre'],0)
                    for source in ('physical_start','visible_start'):
                        self.assertTrue(row[source]['ok'])
                        self.assertLessEqual(row[source]['lateral_mm'],.28)
                        self.assertLessEqual(row[source]['error_mm'],.40)
                        self.assertGreaterEqual(row[source]['clearance_mm'],.4)
                    if row['loss_mm']>1.e-7:
                        pulled.append((group,name,i))
                        self.assertLessEqual(row['loss_mm'],.15)
        self.assertEqual(pulled,[('off_axis','view_0',1)])
        grades['off_axis']['view_3'][0]['replayed'] = False
        self.assertFalse(bounded.summarize(grades)['passed'])


if __name__=='__main__':
    unittest.main()
