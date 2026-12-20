"""Test the native contour/depth envelope without simulator or external files."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_corner_depth_audit as study
from phase4_corner_depth_audit import eye,HOME,ROOT,read,sha


def table():
    return [dict(height=h,radius=r,rows=[4,5,6],u=[.18]*3,chord=[.19]*3,norm=[.17]*3)
            for h in eye.HEIGHTS for r in eye.RADII]


class CornerDepth(unittest.TestCase):
    def test_geometric_tip_and_obstructed_face(self):
        rgb = np.zeros((160,160,3),np.uint8)
        z = np.full((160,160),.13)
        for i in range(30):
            rgb[78+i,80-i:81+i] = [215,105,120]
        tip = dict(uv=[80.,80.])
        for h in (8,12):
            np.testing.assert_allclose(eye.apex((rgb,z),tip,h),[80.,77.5])
        rgb[83,80] = 0
        self.assertIsNone(eye.apex((rgb,z),tip,8))
        self.assertIsNone(eye.lift((rgb,z),np.array([80.,83.]),eye.RADII[-1]))
        self.assertIsNone(eye.lift((rgb,z),np.array([1.,1.]),eye.RADII[0]))

    def test_missing_disagreement_and_masked_axes(self):
        t = table()
        self.assertEqual(eye.envelope(t,'spatial')['label'],'would_pull')
        t[-1]['norm'] = [.01]*3
        self.assertEqual(eye.envelope(t,'spatial')['reason'],'disagree')
        self.assertEqual(eye.envelope(t,'joint')['label'],'would_pull')
        t[-1]['chord'] = [.20,.40,.60]
        self.assertEqual(eye.envelope(t,'joint')['reason'],'dispersion')
        t[-1]['rows'] = [5,6,7]
        self.assertEqual(eye.envelope(t,'joint')['reason'],'support')
        self.assertEqual(eye.envelope(t,'bearing')['label'],'would_pull')
        with self.assertRaises(Exception):
            eye.envelope(t[:-1],'joint')

    def test_material_exclusion(self):
        def item(group,img,state,error):
            return dict(group=group,images=[img],geometry=state,delta_mm=[error]*4,
                        methods={'joint':dict(bounds=[0.,0.])})
        rows = [item('held','a','q',.1),item('train','b','q',.7),item('train','a','r',.8),
                item('train','c','s',.02),item(study.TARGET,'d','z',1.)]
        self.assertEqual(study.fit(rows,'held'),dict(n=1,radius=.02))

    def test_archived_corners(self):
        p = HOME/study.ID
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'40b527b5703551b3500ed45d9f3f591614eae37efa7e99372d58f71eafee1c95')
        self.assertEqual(s['lock'],sha(p/'lock.json'))
        self.assertEqual(s['scores'],sha(p/'scores.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        for name,digest in read(p/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/name),digest)
        for name,(tag,pin) in study.PINS.items():
            self.assertEqual(sha(HOME/name/tag/'summary.json'),pin)
        rows = read(p/'scores.json')['records']
        result = study.summarize(rows)
        self.assertEqual(result,{k:s[k] for k in result})
        self.assertEqual([s[k] for k in ('total','unique_images','unique_material')],[138,110,96])
        a,b = s['results']['joint'],s['results']['calibrated']
        self.assertEqual((a['correct'],a['false_quiet'],a['unknown']),(81,3,54))
        self.assertEqual((b['correct'],b['errors'],b['unknown']),(6,0,132))
        self.assertFalse(s['candidates'] or s['authority'] or s['qualification'] or s['independent_trials'])
        x = deepcopy(rows[0])
        x['transverse'] = 'unknown'
        self.assertEqual(study.decide(x,'joint',.01)[0],'unknown')
        with self.assertRaises(Exception):
            study.summarize(rows[1:])


if __name__=='__main__':
    unittest.main()
