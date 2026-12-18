"""Two correlated metal cues may disagree. Never average away a failed guard."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_third_metal as study
from phase4_third_metal import optical,read,sha


class StagedMetal(unittest.TestCase):
    def calibration(self):
        return dict(offset_mm=[.1,-.2,3.],cov_mm2=[[.04,0.,0.],[0.,.04,.03],[0.,.03,.04]])

    def test_common_surface_cancels_with_covariance(self):
        group = self.calibration()
        distance,sigma = optical.offset(group)
        self.assertAlmostEqual(distance,-3.2)
        self.assertAlmostEqual(sigma,np.sqrt(.02))
        x = dict(distal_samples=600,flank_samples=270,projection_mm=-3.17)
        estimate = optical.axial(x,.06,group)
        self.assertAlmostEqual(estimate['distal'],-.06)
        self.assertAlmostEqual(estimate['flank'],-.03)
        shifted = dict(group,offset_mm=[.1,.1,3.3])
        self.assertAlmostEqual(optical.axial(x,.06,shifted)['flank'],estimate['flank'])
        self.assertTrue(estimate['consistent'])
        self.assertFalse(optical.axial(dict(x,projection_mm=-2.8),.06,group)['consistent'])

    def test_refuse_invalid_measurement(self):
        group = self.calibration()
        x = dict(distal_samples=600,flank_samples=270,projection_mm=-3.17)
        for err in (dict(projection_mm=np.nan),dict(flank_samples=10),dict(distal_samples=0)):
            with self.assertRaises(ValueError):
                optical.axial(dict(x,**err),.06,group)
        for bad in (np.zeros((3,3)),np.array([[1,0,0],[0,1,.1],[0,0,1]])):
            with self.assertRaises(ValueError):
                optical.axial(x,.06,dict(group,cov_mm2=bad))

    def test_both_views_and_physical_counterexample(self):
        rows = {s+'/'+k:{} for s in study.STUDIES for k in study.SLOTS}
        pair = rows[next(iter(rows))]
        pair['shots'] = {k:dict(digest=k,comparison=dict(consistent=True),
                         errors=dict(raw=.1,distal=.04,flank=.07)) for k in study.KEYS[2:]}
        pair['preview'] = dict(ok=True,offsets=[dict(exact=True),dict(exact=False)])
        pair['tests'] = [dict(shift=x,valid=x==0.,decisions={
            m:dict(ok=m!='raw' and x==0.) for m in study.MODES}) for x in study.SHIFTS]
        self.assertTrue(study.summarize(rows)['eligible'])
        shot = pair['shots'][study.KEYS[-1]]
        shot['comparison']['consistent'] = False
        self.assertFalse(study.summarize(rows)['eligible'])
        shot['comparison']['consistent'] = True
        pair['tests'][1]['decisions'] = pair['tests'][0]['decisions']
        report = study.summarize(rows)
        self.assertEqual(report['stats']['joint']['false_accepts'],1)
        self.assertFalse(report['eligible'])
        rows.popitem()
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'9a17da7fe2a7dcfd1fb5d9ca8b7f1b68810d7b838235d16ac6a203e0412cbe05')
        self.assertEqual(sha(root/'lock.json'),'fb890df04ac81c450c6f5bdca9dd0fc03e606eed03b5ddc69d30a811c3f50e88')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['pairs'],report['invalid']),(52,40,84))
        self.assertEqual(report['correct'],40)
        self.assertEqual(report['stats']['joint']['accepted'],40)
        self.assertEqual(report['stats']['joint']['false_accepts'],1)
        self.assertFalse(report['eligible'] or report['authority'])
        for record in rows.values():
            if record and record['preview']:
                preview = record['preview']
                self.assertEqual([v['mm'] for v in preview['offsets']],[-.05,.05])
                self.assertEqual(preview['ok'],bool(preview['aligned'] and preview['intact']
                                 and preview['room_mm']>0. and preview['exact']))
