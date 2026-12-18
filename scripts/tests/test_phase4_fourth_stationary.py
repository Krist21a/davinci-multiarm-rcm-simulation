from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fourth_stationary as study
from phase4_fourth_stationary import material,read,sha


class StationaryLip(unittest.TestCase):
    def views(self):
        return [dict(precision_sigma_mm=.03,face_sigma_mm=.04,digest=str(i),prefix=7,
                     precision=[0.,0.,.12],face=[0.,0.,.12]) for i in range(4)]

    def test_uniform_bias_is_not_motion(self):
        v = self.views()
        axis = np.asarray([0.,0.,1.])
        for r in v:
            for field in ('face','precision'):
                r[field][2] -= .0002
        data = material.consistency(v,axis)
        self.assertAlmostEqual(data['precision']['ratio'],0.)
        for r in v[2:]:
            r['precision'][2] += .0001
        moved = material.consistency(v,axis)
        self.assertAlmostEqual(moved['precision']['drift_mm'],.1)
        self.assertAlmostEqual(moved['precision']['sigma_mm'],.03)
        a = study.decision(False,True,moved)
        self.assertTrue(a['face_2'])
        self.assertFalse(a['joint_3'])
        self.assertFalse(study.decision(True,False,data)['joint_3'])

    def test_distinct_near_frame_and_valid_scatter(self):
        for key,val in [('digest','2'),('face_sigma_mm',0.),('precision_sigma_mm',np.nan),('prefix',5)]:
            v = self.views()
            v[0][key] = val
            with self.assertRaises(ValueError):
                material.consistency(v,np.asarray([0.,0.,1.]))

    def test_reject_changed_sealed_reading(self):
        rows = read(study.HOME/study.ID/'scores.json')
        altered = deepcopy(rows)
        altered[study.REFUSAL]['tests'][0]['local']['joint_3'] = None
        with self.assertRaisesRegex(ValueError,'inconsistent veto'):
            study.summarize(altered)
        rows.pop(study.REFUSAL)
        with self.assertRaisesRegex(ValueError,'missing slot'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'6df17009f5186986ef49dcdb28ceb3b7761dd01e7c008635ca0f63c842143a19')
        self.assertEqual(sha(root/'lock.json'),'617ee8a8c11adcce52fa710c883d0e4ae9bd4ac7b44f57c4f16261127b754284')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['pairs'],report['outside'],report['missing']),(49,243,0))
        self.assertFalse(report['eligible'])
        m = report['methods']
        self.assertEqual(m['precision_3'],dict(accepted=47,lost=1,recovered=True,local=0,common=3))
        self.assertEqual((m['original']['local'],m['original']['common']),(1,1))
        self.assertEqual((m['precision']['local'],m['precision']['common']),(5,3))
