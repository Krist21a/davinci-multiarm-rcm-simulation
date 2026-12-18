"""Angle comparison must preserve measured faces and original support decisions."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('analysis','task','vision','tests')]
import phase4_grasp_aperture as study
from phase4_grasp_aperture import read,sha


class Aperture(unittest.TestCase):
    def test_kinematic_extrapolation(self):
        local = np.array([[0.,0.,0.],[.002,0.,0.],[0.,.001,0.],[0.,0.,.012],[.008,.003,.012]])
        pivot = np.array([0.,.001,-.023])
        slide = np.array([0.,0.,.0042])
        def points(q):
            return (local-pivot)@Rotation.from_rotvec([q,0.,0.]).as_matrix()+pivot+slide*q
        meshes = [points(q) for q in study.ANGLES]
        at,rate = study.fit(meshes)
        np.testing.assert_allclose(rate,slide,atol=1.e-9)
        for q in (.00525,.00775,.00975):
            np.testing.assert_allclose(at(q),points(q),atol=1.e-12)
        with self.assertRaisesRegex(ValueError,'outside range'):
            at(.003)
        meshes[-1][0,1] += .00005
        with self.assertRaisesRegex(ValueError,'rigid fit'):
            study.fit(meshes)

    def test_changes_only_final_closures(self):
        for mode in ('same','left','right','both'):
            world = SimpleNamespace(code='')
            study.adjust(world,mode,[[0.,0.,0.]]*4)
            self.assertEqual('for k=29,' in world.code,mode in ('left','both'))
            self.assertEqual('for k=15,' in world.code,mode in ('right','both'))
            self.assertNotIn('mu=',world.code)
            self.assertNotIn('T.x',world.code)
            if mode=='same':
                self.assertEqual(world.code,'')

    def test_short_hold_and_slip_do_not_pass(self):
        row = dict(last_tick=419,completed=True,alarms=[],supported_mm=1.5,max_drift_mm=[.10,.14],
                   retained=[3,3],minimum_deep=[2,2],transfer_mm=[.19,.20],peak_strain=.12)
        study.review_motion(row)
        for change in (dict(last_tick=413),dict(alarms=['psm1:slip']),dict(max_drift_mm=[.10,.15]),
                       dict(retained=[3,2]),dict(transfer_mm=[.19,.12])):
            with self.assertRaises(ValueError):
                study.review_motion(dict(row,**change))
        with self.assertRaisesRegex(ValueError,'missing aperture runs'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'b85343694f49b438a55ff860fd8d65df63ff126b86ca212f456b64987ed8f7eb')
        self.assertEqual(sha(root/'lock.json'),'8e92261e282762d7adc6e382072a03ff1686e8cc60932eef1849a2637a5d52eb')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['trials'],report['controls'],report['completed']),(32,8,5))
        self.assertIsNone(report['selected'])
        self.assertFalse(report['eligible'] or report['authority'] or report['qualification'])
        self.assertEqual(report['groups']['1_both']['supported_mm'],[1.5]*4)
        self.assertEqual(report['groups']['1_both']['completed'],3)
        self.assertEqual(rows[study.SLOTS[1]]['1_both']['result']['last_tick'],414)
        self.assertEqual(report['groups']['1_both']['alarms'][1],['psm3:slip'])
