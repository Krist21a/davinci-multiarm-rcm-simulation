"""Pin interrupted fits, enforce training support and reject changed optical payloads."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_visible_v2 as fit
from phase4_hold_visible_v2 import prior,old,HOME,sha,read
from phase4_hold_contour_fit import load_profile,Localizer


class TrainingTest(unittest.TestCase):
    def test_support(self):
        root = HOME/fit.ID
        plan,scores,report = [read(root/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(root/'summary.json'),'38324910e21f78a418928a00f375399f4825309fab7933f48eb887e8e436d188')
        self.assertEqual(plan['first_counts'],[[40,40],[30,40],[0,40],[0,40]])
        self.assertEqual(plan['columns'],[14])
        self.assertEqual(plan['rows'],[4,5,6,7])
        self.assertEqual(list(scores),list(plan['family_pins']))
        for module,key in ((old,'failed_start'),(prior,'interrupted')):
            folder = HOME/module.ID
            self.assertEqual(list(folder.iterdir()),[folder/'start.json'])
            self.assertEqual(sha(folder/'start.json'),plan[key])
        for path,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(report,dict(fit.summarize(scores),profile=sha(root/'profile.json'),
                                    scores=sha(root/'scores.json'),start=sha(root/'start.json')))
        self.assertEqual(report['used'],[[1920]]*4)
        self.assertFalse(report['qualification'] or report['authority'])
        for value in (0,41,12.25):
            changed = deepcopy(scores)
            changed['family_047'][1][0] = value
            with self.assertRaises(ValueError):
                fit.summarize(changed)
        data = (root/'profile.json').read_bytes()
        values = load_profile(data,report['profile'])
        self.assertEqual(values.shape,(4,61,61))
        Localizer(values)
        with self.assertRaises(ValueError):
            load_profile(data+b' ',report['profile'])
        with self.assertRaises(ValueError):
            Localizer(np.zeros_like(values))

    def test_interior_and_visibility(self):
        mask = np.zeros(old.worker.native.SHAPE,bool)
        mask[100:160,100:120] = True
        points = np.asarray([[[119.25,115.]],[[130.,120.]],[[105.,125.]],[[105.,140.]]])
        with patch.object(prior,'worker',old.worker,create=True):
            pixels,visible = prior.visible(mask,points)
            self.assertEqual(visible.tolist(),[[True],[False],[True],[True]])
            self.assertEqual(pixels[0,0,30,30],.75)
            self.assertFalse(pixels[1].any())
            points[0,0,1] = 29.99
            with self.assertRaises(ValueError):
                prior.visible(mask,points)
        with self.assertRaises(ValueError):
            fit.profile(np.zeros(fit.SHAPE),np.full((4,1),1920))


if __name__=='__main__':
    unittest.main()
