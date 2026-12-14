"""Geometry, missingness and temporal alignment for archived training WORK."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_work_training as work


def example():
    R = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    origin = np.array([.19,-.047,.025])
    local = np.array([.005,.001,.13])
    move = np.array([.001,-.002,.0001])
    calls,poses = [],[]
    for i in range(5):
        jaw = 'closed' if i==0 else 'open'
        # The camera moves and its axes rotate after entry.
        rotation = R if i==0 else np.eye(3)
        eye = origin if i==0 else origin-.03
        tcp = origin+R@(local+move*i)
        poses.append(dict(jaw=jaw,stamp=4*i+1,R=rotation,t=eye,tcp=tcp))
        calls.append(dict(ms=25,jaw=jaw,tip=rotation.T@(tcp-eye),landmark=None))
    basis = np.eye(3)[:2]
    calls[0].update(axes=basis@R,landmark=dict(prefix=0,point_m=local+move,displacement_m=move))
    return calls,poses,basis


class TrainingWORK(unittest.TestCase):
    def test_receipt_includes_every_shutter(self):
        home = ROOT/'validation/task/phase4_work_training_v1'
        path = home/'summary.json'
        self.assertEqual(work.sha(path),'b730ff39a48e373c4d0080a5c2f14e0e98ac57c9bcbcd180cf9404523bc4ac64')
        doc = work.read(path)
        self.assertEqual(doc['lock'],work.sha(home/'lock.json'))
        lock = work.read(home/'lock.json')
        self.assertEqual(len(lock['files']),48)
        for v in (lock,doc):
            self.assertEqual(v['spec'],work.sha(work.SPEC))
            self.assertEqual(v['source'],work.sha(Path(work.__file__)))
        self.assertEqual(doc['training'],work.sha(work.HOME/'train-summary.json'))
        self.assertTrue(doc['posthoc'] and not doc['online'] and not doc['qualification'])
        self.assertEqual((doc['episodes'],doc['views']),(384,1920))
        self.assertEqual([v['guide_m'] for v in doc['bands']],work.BANDS)
        for band in doc['bands']:
            self.assertEqual(band['episodes'],96)
            self.assertEqual(band['missing_entry']+band['wrong_prefix'],0)
            self.assertEqual(band['closed']['tip_mm']['available'],96)
            self.assertEqual(band['open']['tip_mm']['available'],384)
            self.assertEqual(band['incomplete_open']+band['open_over_limit'],0)
            for key in ('point_mm','move_mm'):
                self.assertEqual(band[key]['available'],96)
                self.assertLessEqual(band[key]['maximum'],.40)
                self.assertLessEqual(band[key]['p95'],.25)
        self.assertEqual(doc['total']['point_mm']['above']['0.25'],1)
        self.assertEqual(doc['total']['move_mm']['above']['0.25'],2)

    def test_entry_requires_optically_closed_jaws_and_a_chart(self):
        arrays = object(),object(),object()
        offsets,fit = object(),object()
        with patch.object(work.chart.prior.tip,'estimate') as tip, \
             patch.object(work.chart,'calibrated') as calibrated, \
             patch.object(work.chart,'landmark') as landmark:
            for record in ({},dict(jaw='open',tip_m=[0.,0.,.1])):
                tip.return_value = record
                self.assertIsNone(work.observe(arrays,offsets,fit)['landmark'])
            calibrated.assert_not_called()
            tip.return_value = dict(jaw='closed',tip_m=[0.,0.,.12])
            calibrated.return_value = dict(observed=False)
            self.assertIsNone(work.observe(arrays,offsets,fit)['landmark'])
            tip.assert_called_with(*arrays,offsets)
            calibrated.assert_called_once_with(*arrays,offsets,fit)
            landmark.assert_not_called()
            frame = dict(observed=True,u=[1,0,0],v=[0,1,0])
            calibrated.return_value = frame
            landmark.return_value = dict(prefix=3)
            self.assertEqual(work.observe(arrays,offsets,fit)['landmark']['prefix'],3)
            landmark.assert_called_once_with(frame)

    def test_pose_and_point_must_use_entry_camera(self):
        row = work.errors(*example())
        self.assertAlmostEqual(row['axis_deg'],0.)
        self.assertAlmostEqual(row['point_mm'],0.)
        self.assertAlmostEqual(row['move_mm'],0.)
        self.assertTrue(all(s['tip_mm']<1e-10 for s in row['measurements']))
        calls,poses,axes = example()
        calls[0]['landmark']['point_m'] += [.00035,0.,0.]
        row = work.errors(calls,poses,axes)
        self.assertAlmostEqual(row['point_mm'],.35)
        self.assertAlmostEqual(row['move_mm'],0.)
        poses[2]['stamp'] = poses[1]['stamp']
        with self.assertRaises((ValueError,RuntimeError)):
            work.errors(calls,poses,axes)

    def test_no_pose_or_entry_substitution(self):
        calls,poses,axes = example()
        calls[0]['landmark'] = None
        calls[3]['tip'] = None
        calls[2]['jaw'] = 'closed'
        rows = [work.errors(calls,poses,axes),work.errors(*example())]
        summary = work.summarize(rows)
        self.assertEqual(summary['episodes'],2)
        self.assertEqual(summary['missing_entry'],1)
        self.assertEqual(summary['point_mm']['available'],1)
        self.assertEqual(summary['open']['missing'],1)
        self.assertEqual(summary['open']['wrong'],1)
        self.assertEqual(summary['open']['tip_mm']['available'],6)
        self.assertEqual(summary['incomplete_open'],1)
        self.assertEqual(summary['open_over_limit'],0)

    def test_single_trajectory_and_pooled_errors_differ(self):
        calls,poses,axes = example()
        calls[4]['tip'] += np.array([0.,.00035,0.])
        calls[4]['ms'] = 201
        bad = work.errors(calls,poses,axes)
        rows = [bad]+[work.errors(*example()) for _ in range(23)]
        total = work.summarize(rows)
        self.assertEqual(total['open_over_limit'],1)
        self.assertEqual(total['open']['ms']['above']['200'],1)
        self.assertLess(total['open']['tip_mm']['p95'],.01)
        self.assertEqual(total['open']['tip_mm']['above'],{'0.25':1,'0.4':0})
        empty = work.distribution([None,None],[3])
        self.assertIsNone(empty['p95'])
        self.assertEqual(empty['available'],0)


if __name__=='__main__':
    unittest.main()
