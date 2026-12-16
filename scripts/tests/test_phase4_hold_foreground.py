"""Foreground RGB tests retain identical D and detect changes in both directions."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_hold_foreground as study
from phase4_hold_foreground import read,sha


class ForegroundAttribution(unittest.TestCase):
    def test_changed_validity_in_both_directions(self):
        a = np.zeros((2,4,3),np.uint8)
        b = np.array([[.12,.11,.11,.11],[0.,0.,.2,.20]],np.float32)
        x = np.full_like(a,245)
        y = np.array([[.11,.12,.111,.108],[0.,.002,0.,.21]],np.float32)
        approach = np.array([[1,0,0,0],[0,1,0,0]],bool)
        reveal = np.array([[0,1,0,0],[0,0,1,1]],bool)
        variants,n = study.probes((a,b),(x,y))
        self.assertEqual(n,5)
        self.assertIs(variants[1][1],y)
        for (rgb,z),mask in zip(variants[2:],(approach,reveal,approach|reveal,~(approach|reveal)),strict=True):
            self.assertIs(z,b)
            np.testing.assert_array_equal(rgb[mask],x[mask])
            np.testing.assert_array_equal(rgb[~mask],a[~mask])
        self.assertFalse(a.any())

    def test_complete_matched_groups(self):
        folder = study.live.HOME/study.ID
        start,lock,scores,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(study.HOME/'summary.json'),start['prior'])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(start['modes'],list(study.MODES))
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(list(lock['files']),[n+'.json' for n in study.live.SLOTS])
        self.assertEqual(dict(study.summarize(scores),lock=report['lock'],scores=report['scores']),report)
        self.assertIs(study.old.MODES,study.PREVIOUS_MODES)
        self.assertEqual([sum(report[k].values()) for k in ('region','direction')],[64,64])
        self.assertTrue(report['synthetic'])
        self.assertFalse(report['authority'] or report['qualification'] or report['online'])
        original = read(study.HOME/'scores.json')
        for name,trial in scores.items():
            for tag,item in trial.items():
                source = original[name][tag]
                self.assertEqual(source['changed'],item['changed'])
                for k in ('confirm','current'):
                    self.assertEqual(item['rows'][k],source['rows'][k])


if __name__=='__main__':
    unittest.main()
