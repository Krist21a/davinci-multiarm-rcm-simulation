"""Limit claims from ideal unoccluded inner tracking to retrospective mechanics."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_right_transfer as study
from phase4_right_transfer import HOME,read,sha


class RightTransfer(unittest.TestCase):
    def test_affine_translation_and_rotated_tool(self):
        x = np.zeros((14,24,3))
        x[:,:,0] = np.arange(24)*.001
        t = np.stack([np.c_[np.eye(3),np.zeros(3)]]*2)
        b = t.copy()
        R = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        b[1,:,:3] = R
        b[1,:,3] = [.001,.002,0.]
        y = x@R.T+b[1,:,3]
        u = np.array([1.,0.,0.])
        result = study.compare(x,y,t,b,u)
        for key in ('fit17','fit18','22'):
            np.testing.assert_allclose(result[key],[21.,0.],atol=1.e-10)
        y[:,22] += [.0001,0.,0.]
        y[:,22,2] += .00015
        result = study.compare(x,y,t,b,u)
        self.assertAlmostEqual(result['22'][1],.15)
        self.assertAlmostEqual(result['fit18'][1],0.)
        with self.assertRaises(ValueError):
            study.extrapolate(np.zeros((4,6,3)),19)

    def test_preserve_blind_spots_and_duplicates(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'efcbc1146e86aa3cbd142a96e9252505b81a7867265d502c835c67e16f86ddd8')
        self.assertEqual(sha(p/'lock.json'),'2881469bf27cb2c541ed4ffc8ee875e5eeb881996aa3237b9c8928c9623e2c28')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'start.json'),study.plan())
        rows = read(p/'scores.json')
        r = study.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(r,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertEqual((r['pairs'],r['unique'],r['recovery']),(516,120,114))
        self.assertEqual((len(r['stops']),len(r['observable'])),(3,1))
        self.assertFalse(r['visual_evidence'] or r['candidates'] or r['authority'] or r['qualification'])
        a,b,c = (r['methods'][k] for k in ('18','fit18','22'))
        self.assertEqual((a['recovery']['direction'],b['recovery']['direction']),(106,113))
        self.assertEqual((a['overall']['patch']['false'],a['unique']['patch']['false']),(77,47))
        self.assertEqual(b['overall']['patch']['false'],165)
        self.assertEqual(c['lead_ticks'],{r['observable'][0]:5})
        self.assertEqual((len(a['extra']),len(b['extra']),len(c['extra'])),(2,2,0))
        self.assertEqual(c['overall']['drift'],dict(positive=28,false=5,missed=16))
        rows['events'][r['observable'][0]].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
