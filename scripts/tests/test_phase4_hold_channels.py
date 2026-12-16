"""Synthetic interventions stay separate from physical frames and supply no permission."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_hold_channels as study
from phase4_hold_channels import sha,read


class ChannelAttribution(unittest.TestCase):
    def test_complementary_inputs_keep_source_values(self):
        before = np.zeros((2,3,3),np.uint8),np.array([[.1,.1,.1],[0.,0.,.002]],np.float32)
        after = np.full((2,3,3),213,np.uint8),np.array([[.1,.101,.105],[0.,.002,0.]],np.float32)
        a,x = deepcopy(before),deepcopy(after)
        images,n = study.probes(before,after)
        far,near,rgb,z,changed,other = images
        self.assertEqual(n,3)
        mask = np.array([[False,False,True],[False,True,True]])
        for i in range(2):
            np.testing.assert_array_equal(a[i],far[i])
            np.testing.assert_array_equal(x[i],near[i])
            np.testing.assert_array_equal(rgb[i],(x if i==0 else a)[i])
            np.testing.assert_array_equal(z[i],(a if i==0 else x)[i])
            np.testing.assert_array_equal(changed[i][mask],x[i][mask])
            np.testing.assert_array_equal(changed[i][~mask],a[i][~mask])
            np.testing.assert_array_equal(other[i][mask],a[i][mask])
            np.testing.assert_array_equal(other[i][~mask],x[i][~mask])
        after[1][1,0] = np.nan
        with self.assertRaises(ValueError):
            study.probes(before,after)

    def test_missing_estimate_is_not_a_match(self):
        p = dict(current=[[None,None,[1.,2.]]],track=[[None,None,[1.,6.]]],
                 common=[[False,False,True]],accepted=[[False,False,True]])
        other = dict(p,current=[[None,None,[4.,6.]]])
        item = study.compare(p,p,other,0)
        self.assertEqual((item['near'],item['far'],item['separation']),(5.,0.,4.))
        other['current'][0][2] = None
        self.assertIsNone(study.compare(p,p,other,0)['near'])
        other['current'][0][2] = [np.inf,1.]
        with self.assertRaises(ValueError):
            study.compare(p,p,other,0)

    def test_physical_controls_separate_from_interventions(self):
        home = study.live.HOME/study.ID
        start,lock,scores,report = [read(home/(s+'.json')) for s in ('start','lock','scores','summary')]
        self.assertEqual(sha(home/'start.json'),lock['start'])
        self.assertEqual(sha(home/'lock.json'),report['lock'])
        self.assertEqual(sha(home/'scores.json'),report['scores'])
        self.assertEqual(sha(study.HOME/'summary.json'),start['prior'])
        self.assertEqual(list(lock['files']),[k+'.json' for k in study.live.SLOTS])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(start['modes'],list(study.MODES))
        for k,v in study.summarize(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['synthetic'])
        self.assertFalse(report['authority'] or report['online'] or report['qualification'])
        self.assertEqual(report['pairs'],16)
        self.assertEqual(report['modes']['current']['disagree'],64)
        for k in ('channels','area'):
            self.assertEqual(sum(report[k].values()),64)
        changed = scores[study.live.SLOTS[0]][study.NEAR[0]]['rows']
        changed['current_rgb'][0]['near'] = None
        self.assertGreater(study.summarize(scores)['channels']['missing'],0)
        changed['current'].pop()
        with self.assertRaises(ValueError):
            study.summarize(scores)


if __name__=='__main__':
    unittest.main()
