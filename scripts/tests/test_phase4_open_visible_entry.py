"""Keep missing optical evidence a refusal and preserve both archived entrance results."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_open_visible_entry_replay_v2 as trial
from phase4_open_visible_entry_replay_v2 import HOME,eye,sha,read


class OpenEntry(unittest.TestCase):
    def test_only_one_metal_shadow_permitted(self):
        u = np.arange(-44,45)
        d = np.arange(155,-1,-1)[:,None]
        skin = np.broadcast_to(d<=95,(156,len(u))).copy()
        covered = (u>=-29)&(u<=-5)
        metal = (d>=27)&(d<=110)&covered
        skin[metal] = False
        edge = np.where(covered,26,95)
        span = np.where(covered,0,12)
        def fit():
            return eye.edge_fit(u,edge,span,skin,metal)
        visible,level = fit()
        self.assertEqual(level,95.)
        self.assertTrue(np.array_equal(visible,~covered))
        for idx in (0,13,44,62):
            span[idx] = 0
            with self.assertRaises(ValueError):
                fit()
            span[idx] = 12
        edge[-1] -= 9
        with self.assertRaises(ValueError):
            fit()
        edge[-1] += 9
        skin[155-88,-1] = False
        with self.assertRaises(ValueError):
            fit()
        skin[155-88,-1] = True
        metal[:,:] = False
        with self.assertRaises(ValueError):
            fit()

    def test_registered_known_image_evidence(self):
        for key,expected in ((trial.base.ID,0),(trial.ID,4)):
            root = HOME/key
            protocol,lock,grades,report = [read(root/(kind+'.json')) for kind in
                                           ('start','lock','scores','summary')]
            self.assertEqual(protocol['parent'],trial.base.PIN)
            self.assertEqual(protocol['id'],key)
            self.assertEqual(protocol['slots'],list(grades))
            self.assertEqual(lock['start'],sha(root/'start.json'))
            self.assertEqual(report['scores'],sha(root/'scores.json'))
            self.assertEqual(report['lock'],sha(root/'lock.json'))
            self.assertEqual(report['unchanged'],4)
            self.assertEqual(report['verified'],expected)
            self.assertEqual(report['passed'],bool(expected))
            self.assertFalse(report['authority'] or report['new_families'])
            for k,pin in protocol['sources'].items():
                self.assertEqual(sha(ROOT/k),pin,k)
            for item in grades.values():
                self.assertTrue(item['same'])
                if not expected:
                    self.assertEqual(item['failed_at'],'wall')
                    self.assertFalse(item['passed'])
                    continue
                self.assertTrue(item['passed'] and item['static']['exact_three'])
                self.assertLess(item['tip_mm'],.05)
                self.assertLessEqual(item['ms'],200.)
                self.assertGreater(item['static']['room_mm'],0.)
                self.assertFalse(item['static']['off_centre'])
                decision = item['proposal']
                self.assertLessEqual(decision['change_mm'],.05)
                self.assertGreater(decision['margin_mm'],0.)
                self.assertLessEqual(decision['projection']['travel_mm'],decision['cap_mm'])
                self.assertLessEqual(decision['cap_mm'],3.)
                self.assertLessEqual(decision['projection']['loss_mm'],.15)
        self.assertEqual(protocol['prior'],sha(HOME/trial.base.ID/'summary.json'))
        self.assertEqual(protocol['interruption'],trial.PIN)


if __name__=='__main__':
    unittest.main()
